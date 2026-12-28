module loader

import crypto.sha256
import encoding.binary
import json2
import math
import os

fn json_any_to_u64(v json2.Any, ctx string) !u64 {
	match v {
		u8 { return u64(v) }
		u16 { return u64(v) }
		u32 { return u64(v) }
		u64 { return v }
		i8 {
			if v < 0 {
				return error('trellis_v4.json field ${ctx} must be non-negative: ${v}')
			}
			return u64(v)
		}
		i16 {
			if v < 0 {
				return error('trellis_v4.json field ${ctx} must be non-negative: ${v}')
			}
			return u64(v)
		}
		int {
			if v < 0 {
				return error('trellis_v4.json field ${ctx} must be non-negative: ${v}')
			}
			return u64(v)
		}
		i64 {
			if v < 0 {
				return error('trellis_v4.json field ${ctx} must be non-negative: ${v}')
			}
			return u64(v)
		}
		f32 {
			vf := f64(v)
			if math.is_nan(vf) || math.is_inf(vf, 0) || vf < 0.0 || math.floor(vf) != vf || vf > 4294967295.0 {
				return error('trellis_v4.json field ${ctx} must be a non-negative integer: ${v}')
			}
			return u64(vf)
		}
		f64 {
			if math.is_nan(v) || math.is_inf(v, 0) || v < 0.0 || math.floor(v) != v || v > 9007199254740992.0 {
				return error('trellis_v4.json field ${ctx} must be a non-negative integer: ${v}')
			}
			return u64(v)
		}
		else {
			return error('trellis_v4.json field ${ctx} must be an integer')
		}
	}
}

fn json_require_u32(m map[string]json2.Any, key string, ctx string) !u32 {
	if key !in m {
		return error('trellis_v4.json missing required field ${ctx}${key}')
	}
	val := json_any_to_u64(m[key] or { return error('trellis_v4.json missing required field ${ctx}${key}') }, '${ctx}${key}')!
	if val > u64(0xffffffff) {
		return error('trellis_v4.json field ${ctx}${key} exceeds u32 max: ${val}')
	}
	return u32(val)
}

fn json_any_to_u8(v json2.Any, ctx string) !u8 {
	val := json_any_to_u64(v, ctx)!
	if val > u64(255) {
		return error('trellis_v4.json field ${ctx} exceeds u8 max: ${val}')
	}
	return u8(val)
}

fn json_any_to_f32(v json2.Any, ctx string) !f32 {
	match v {
		f32 { return v }
		f64 { return f32(v) }
		i8 { return f32(v) }
		i16 { return f32(v) }
		int { return f32(v) }
		i64 { return f32(v) }
		u8 { return f32(v) }
		u16 { return f32(v) }
		u32 { return f32(v) }
		u64 { return f32(v) }
		else {
			return error('trellis_v4.json field ${ctx} must be a number')
		}
	}
}

fn json_as_object(v json2.Any, ctx string) !map[string]json2.Any {
	match v {
		map[string]json2.Any { return v }
		else { return error('trellis_v4.json field ${ctx} must be an object') }
	}
}

fn json_as_array(v json2.Any, ctx string) ![]json2.Any {
	match v {
		[]json2.Any { return v }
		else { return error('trellis_v4.json field ${ctx} must be an array') }
	}
}

fn json_require_string(m map[string]json2.Any, key string, ctx string) !string {
	if key !in m {
		return error('trellis_v4.json missing required field ${ctx}${key}')
	}
	val := m[key] or { return error('trellis_v4.json missing required field ${ctx}${key}') }
	match val {
		string { return val }
		else { return error('trellis_v4.json field ${ctx}${key} must be a string') }
	}
}

fn parse_rotation_group(v json2.Any, key string) !RotationGroup {
	match v {
		string {
			match v {
				'none' { return .none }
				'attn_in' { return .attn_in }
				'mlp_in' { return .mlp_in }
				else { return error('trellis_v4.json invalid rotation_groups[${key}]: ${v}') }
			}
		}
		else {
			code := json_any_to_u64(v, 'rotation_groups[${key}]')!
			match code {
				0 { return .none }
				1 { return .attn_in }
				2 { return .mlp_in }
				else { return error('trellis_v4.json invalid rotation_groups[${key}] code: ${code}') }
			}
		}
	}
}

fn parse_overlay_kind(v json2.Any, ov_name string) !OverlayTensorKind {
	match v {
		string {
			match v {
				'scale' { return .scale }
				'norm' { return .norm }
				'side_vector' { return .side_vector }
				'discrete_code' { return .discrete_code }
				else { return error('trellis_v4.json invalid overlay kind for ${ov_name}: ${v}') }
			}
		}
		else {
			code := json_any_to_u64(v, 'overlays[${ov_name}].kind')!
			match code {
				0 { return .scale }
				1 { return .norm }
				2 { return .side_vector }
				3 { return .discrete_code }
				else { return error('trellis_v4.json invalid overlay kind code for ${ov_name}: ${code}') }
			}
		}
	}
}

fn parse_trellis_v4_manifest_json(txt string) !TrellisManifestHeader {
	if txt.trim_space().len == 0 {
		return error('trellis_v4.json is empty')
	}
	raw := json2.decode[json2.Any](txt)!
	root := json_as_object(raw, 'root')!
	format_version := json_require_u32(root, 'format_version', '')!
	required_min_engine_ver := json_require_u32(root, 'required_min_engine_ver', '')!
	manifest_crc32 := json_require_u32(root, 'manifest_crc32', '')!

	mut rotation_groups := map[string]RotationGroup{}
	if 'rotation_groups' in root {
		rg_map := json_as_object(root['rotation_groups'] or { json2.Any(map[string]json2.Any{}) }, 'rotation_groups')!
		for k, rv in rg_map {
			if k.len == 0 {
				return error('trellis_v4.json rotation_groups key must be non-empty')
			}
			rotation_groups[k] = parse_rotation_group(rv, k)!
		}
	}

	mut expert_codebooks := []u8{}
	if 'expert_codebooks' in root {
		cb_items := json_as_array(root['expert_codebooks'] or { json2.Any([]json2.Any{}) }, 'expert_codebooks')!
		expert_codebooks = []u8{cap: cb_items.len}
		for i, item in cb_items {
			expert_codebooks << json_any_to_u8(item, 'expert_codebooks[${i}]')!
		}
	}

	mut overlays := []TrellisTensorOverlay{}
	if 'overlays' in root {
		ov_items := json_as_array(root['overlays'] or { json2.Any([]json2.Any{}) }, 'overlays')!
		overlays = []TrellisTensorOverlay{cap: ov_items.len}
		for i, item in ov_items {
			ctx := 'overlays[${i}].'
			ov_map := json_as_object(item, 'overlays[${i}]')!
			name := json_require_string(ov_map, 'name', ctx)!
			if name.len == 0 {
				return error('trellis_v4.json overlay tensor name must be non-empty')
			}
			if 'kind' !in ov_map {
				return error('trellis_v4.json missing required field ${ctx}kind')
			}
			kind := parse_overlay_kind(ov_map['kind'] or { return error('trellis_v4.json missing required field ${ctx}kind') }, name)!
			base_crc32 := json_require_u32(ov_map, 'base_crc32', ctx)!
			if 'values' !in ov_map {
				return error('trellis_v4.json missing required field ${ctx}values')
			}
			val_items := json_as_array(ov_map['values'] or { return error('trellis_v4.json missing required field ${ctx}values') }, '${ctx}values')!
			mut vals := []f32{cap: val_items.len}
			for j, vj in val_items {
				vals << json_any_to_f32(vj, '${ctx}values[${j}]')!
			}
			overlays << TrellisTensorOverlay{
				name:       name
				kind:       kind
				values:     vals
				base_crc32: base_crc32
			}
		}
	}

	return TrellisManifestHeader{
		format_version:          format_version
		required_min_engine_ver: required_min_engine_ver
		rotation_groups:         rotation_groups
		expert_codebooks:        expert_codebooks
		overlays:                overlays
		manifest_crc32:          manifest_crc32
	}
}

pub fn load_model_manifest(dir string) !ModelManifest {
	// FITQ model folders carry exactly one *.fitq weights file plus the
	// verified config/tokenizer/stats pairing (§2). Detect the folder format
	// before touching the safetensors path so a FITQ folder never falls
	// through to an empty-shard manifest.
	if fitq_dir_has_weights(dir) {
		return load_fitq_model_manifest(dir)!
	}
	if exlr8_dir_is_release(dir) {
		return exlr8_build_model_manifest(dir, '')!
	}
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
		cfg.has_mtp = false
		mut lt := []string{cap: 24}
		for l := 0; l < 24; l++ {
			lt << if (l + 1) % 5 == 0 { 'full_attention' } else { 'sliding_attention' }
		}
		cfg.layer_types = lt
	}
	// Validate any shard basenames declared in model.safetensors.index.json against path traversal.
	idx_path := os.join_path(dir, 'model.safetensors.index.json')
	if os.exists(idx_path) {
		idx_txt := os.read_file(idx_path) or {
			return error('failed to read ${idx_path}: ${err}')
		}
		if idx_txt.len > 0 {
			idx_root := json2.decode[json2.Any](idx_txt)!.as_map()
			if 'weight_map' in idx_root {
				wm := (idx_root['weight_map'] or { json2.Any(map[string]json2.Any{}) }).as_map()
				for _, shard_any in wm {
					validate_shard_basename(shard_any.str())!
				}
			}
		}
	}
	// Validate optional trellis v4 manifest when present alongside model shards.
	v4_path := os.join_path(dir, 'trellis_v4.json')
	mut has_v4 := false
	mut v4_hdr := TrellisManifestHeader{}
	if os.exists(v4_path) {
		v4_txt := os.read_file(v4_path)!
		v4_hdr = parse_trellis_v4_manifest_json(v4_txt)!
		calc_crc := compute_trellis_manifest_crc32(&v4_hdr)
		if v4_hdr.manifest_crc32 != calc_crc {
			return error('manifest CRC32 mismatch: stored=0x${v4_hdr.manifest_crc32:08x} calc=0x${calc_crc:08x}')
		}
		has_v4 = true
	}
	entries := os.ls(dir)!
	mut names := []string{}
	for e in entries {
		if e.ends_with('.safetensors') {
			validate_shard_basename(e)!
			names << e
		}
	}
	// Single-shard narrowing for embedding_gemma2: only model.safetensors feeds
	// the text encoder; stray shards (index files never qualify, but a copied
	// ngram_embedding sidecar could) are dropped from the manifest entirely.
	if cfg.model_type == 'embedding_gemma2' && 'model.safetensors' in names {
		names = ['model.safetensors']
	}
	mut base_names := []string{}
	mut overlay_names := []string{}
	for n in names {
		if n.starts_with('exl3_') {
			overlay_names << n
		} else {
			base_names << n
		}
	}
	base_names.sort()
	overlay_names.sort()
	names = []string{cap: base_names.len + overlay_names.len}
	names << base_names
	names << overlay_names
	mut shards := []SafetensorsFile{cap: names.len}
	mut total_bytes := u64(0)
	mut ple_path := ''
	mut seen_base_tensors := map[string]string{}
	for name in names {
		full := os.join_path(dir, name)
		st := open_safetensors_header(full)!
		if !name.starts_with('exl3_') {
			for tname, _ in st.tensors {
				if prev_shard := seen_base_tensors[tname] {
					return error('duplicate tensor ${tname} across base shards ${prev_shard} and ${name}')
				}
				seen_base_tensors[tname] = name
			}
		}
		total_bytes += os.file_size(full)
		if name == 'ngram_embedding.safetensors' {
			ple_path = full
		}
		shards << st
	}
	if cfg.model_type == 'embedding_gemma2' {
		eg2_check_text_set(shards)!
	}
	tmp_manifest := ModelManifest{
		shards: shards
	}
	tensor_index := tmp_manifest.build_tensor_index()
	if has_v4 {
		mut base_crcs := map[string]u32{}
		for ov in v4_hdr.overlays {
			if loc := tensor_index[ov.name] {
				raw := read_tensor_loc_bytes(loc)!
				base_crcs[ov.name] = trellis_crc32_ieee(raw)
			}
		}
		validate_trellis_v4_manifest(&v4_hdr, u32(1), base_crcs, u8(4))!
	}
	mut has_mtp_tensors := false
	for name, _ in tensor_index {
		if name.starts_with('mtp.') {
			has_mtp_tensors = true
			break
		}
	}
	if cfg.mtp_num_hidden_layers > 0 || has_mtp_tensors {
		cfg.has_mtp = true
		if cfg.mtp_num_hidden_layers <= 0 {
			cfg.mtp_num_hidden_layers = 1
		}
	}
	return ModelManifest{
		dir:          dir
		cfg:          cfg
		shards:       shards
		total_bytes:  total_bytes
		ple_path:     ple_path
		tensor_index: tensor_index
	}
}

pub fn (m &ModelManifest) build_tensor_index() map[string]TensorLoc {
	if m.tensor_index.len > 0 {
		return m.tensor_index.clone()
	}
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
	if m.tensor_index.len > 0 {
		if loc := m.tensor_index[name] {
			return loc
		}
		return none
	}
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

fn read_tensor_loc_prefix(loc TensorLoc, max_bytes u64) ![]u8 {
	if loc.meta.length == 0 || max_bytes == 0 {
		return []u8{}
	}
	want := if loc.meta.length < max_bytes { loc.meta.length } else { max_bytes }
	if want > u64(0x7fffffff) {
		return error('tensor ${loc.meta.name} prefix read exceeds max supported size (2 GiB - 1): ${want}')
	}
	if loc.data_offset > (~u64(0)) - loc.meta.offset {
		return error('tensor ${loc.meta.name} offset overflow: ${loc.data_offset} + ${loc.meta.offset}')
	}
	mut f := os.open(loc.shard_path)!
	defer {
		f.close()
	}
	buf := f.read_bytes_at(int(want), loc.data_offset + loc.meta.offset)
	if u64(buf.len) < want {
		return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${buf.len}/${want}')
	}
	return buf
}

pub fn read_tensor_loc_bytes(loc TensorLoc) ![]u8 {
	if loc.meta.length == 0 {
		return []u8{}
	}
	mut f := os.open(loc.shard_path)!
	defer {
		f.close()
	}
	chunk_max := u64(256) * 1024 * 1024
	if loc.meta.length > u64(0x7fffffff) {
		return error('tensor ${loc.meta.name} exceeds max supported read size (2 GiB - 1): ${loc.meta.length}')
	}
	if loc.data_offset > (~u64(0)) - loc.meta.offset {
		return error('tensor ${loc.meta.name} offset overflow: ${loc.data_offset} + ${loc.meta.offset}')
	}
	if loc.meta.length <= chunk_max {
		buf := f.read_bytes_at(int(loc.meta.length), loc.data_offset + loc.meta.offset)
		if u64(buf.len) < loc.meta.length {
			return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${buf.len}/${loc.meta.length}')
		}
		return buf
	}
	mut out := []u8{cap: int(loc.meta.length)}
	mut rem := loc.meta.length
	mut off := loc.data_offset + loc.meta.offset
	for rem > 0 {
		take := if rem > chunk_max { chunk_max } else { rem }
		part := f.read_bytes_at(int(take), off)
		if u64(part.len) < take {
			return error('short read on ${loc.shard_path} for ${loc.meta.name}: ${u64(out.len) + u64(part.len)}/${loc.meta.length}')
		}
		out << part
		off += take
		rem -= take
	}
	return out
}

pub fn (m &ModelManifest) read_tensor_bytes(name string) ![]u8 {
	loc := m.find_tensor(name) or { return error('tensor not found: ${name}') }
	return read_tensor_loc_bytes(loc)
}

pub fn (m &ModelManifest) resolve_quant_tensor_meta(base_name string) ?QuantTensorDesc {
	// 1. Check EXL3 trellis naming (.trellis / .q_weight + .scales / .suh / .svh)
	if w := m.find_tensor('${base_name}.trellis') {
		raw_b := if w.meta.shape.len >= 3 { int(w.meta.shape[2]) } else { 64 }
		bpw := if raw_b > 16 && raw_b % 16 == 0 {
			raw_b / 16
		} else if raw_b >= 24 && raw_b % 8 == 0 && (raw_b / 8) <= 7 {
			100 + raw_b / 8
		} else {
			raw_b
		}
		valid_bpw := (bpw > 0 && bpw <= 16) || (bpw >= 103 && bpw <= 107 && (bpw & 1) == 1)
		if !valid_bpw {
			eprintln('[loader] ERROR: unrecognized EXL3 bits_per_weight=${bpw} (raw_b=${raw_b}) for ${base_name}')
			return none
		}
		cb_id := if mul1_loc := m.find_tensor('${base_name}.mul1') {
			mut id := 2
			if mul1_loc.shard_path.len > 0 || mul1_loc.meta.length > 0 {
				raw := read_tensor_loc_prefix(mul1_loc, 4) or {
					eprintln('[loader] ERROR: failed to read EXL3 codebook selector ${base_name}.mul1: ${err}')
					return none
				}
				if raw.len < 4 {
					eprintln('[loader] ERROR: truncated EXL3 codebook selector ${base_name}.mul1: ${raw.len}/4 bytes')
					return none
				}
				mul_val := u32(raw[0]) | (u32(raw[1]) << 8) | (u32(raw[2]) << 16) | (u32(raw[3]) << 24)
				if mul_val == u32(0x00DCD12D) {
					id = 5
				}
			}
			id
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
			bits_per_weight: bpw
			codebook_id:     cb_id
		}
	}
	if w := m.find_tensor('${base_name}.q_weight') {
		if w.meta.dtype == '' {
			eprintln('[loader] ERROR: missing dtype for ${base_name}.q_weight')
			return none
		}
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
		return QuantTensorDesc{
			base_name:        base_name
			fmt:              .nvfp4
			weight:           w
			scales:           m.find_tensor('${base_name}.weight_scale')
			global_scale_loc: m.find_tensor('${base_name}.weight_global_scale')
			global_scale:     f32(1.0)
			bits_per_weight:  4
		}
	}
	// 2b. Check INT8-W32 naming (.int8_w32 + .int8_w32_scales)
	if w := m.find_tensor('${base_name}.int8_w32') {
		return QuantTensorDesc{
			base_name:       base_name
			fmt:             .int8_w32
			weight:          w
			scales:          m.find_tensor('${base_name}.int8_w32_scales')
			bits_per_weight: 8
		}
	}
	// 3. Check MXFP4 (.weight U8 + .weight_scale U8) or standard unquantized/FP8 weight
	if w := m.find_tensor('${base_name}.weight') {
		if w.meta.dtype == 'U8' {
			if sc := m.find_tensor('${base_name}.weight_scale') {
				if sc.meta.dtype == 'U8' {
					return QuantTensorDesc{
						base_name:       base_name
						fmt:             .mxfp4
						weight:          w
						scales:          sc
						bits_per_weight: 4
					}
				}
			}
		}
		fmt := resolve_raw_quant_format(w.meta.dtype, '${base_name}.weight') or { return none }
		bpw := if fmt == .fp32 {
			32
		} else if fmt == .fp8_e4m3 {
			8
		} else {
			16
		}
		sc_opt := m.find_tensor('${base_name}.weight_scale_inv')
		mut bs_r := 0
		mut bs_c := 0
		if sc := sc_opt {
			if sc.meta.shape.len == 2 && w.meta.shape.len == 2 {
				exp_r := (w.meta.shape[0] + 127) / 128
				exp_c := (w.meta.shape[1] + 127) / 128
				if sc.meta.shape[0] == exp_r && sc.meta.shape[1] == exp_c {
					bs_r = 128
					bs_c = 128
				} else {
					eprintln('[loader] ERROR: weight_scale_inv shape ${sc.meta.shape} != expected [${exp_r}, ${exp_c}] for ${base_name}')
					return none
				}
			} else {
				eprintln('[loader] ERROR: non-2D weight_scale_inv (${sc.meta.shape}) or weight (${w.meta.shape}) for ${base_name}')
				return none
			}
		}
		return QuantTensorDesc{
			base_name:        base_name
			fmt:              fmt
			weight:           w
			scales:           sc_opt
			bits_per_weight:  bpw
			block_scale_rows: bs_r
			block_scale_cols: bs_c
		}
	}
	// 4. Direct raw tensor name (e.g. linear_attn.A_log, linear_attn.dt_bias)
	if w := m.find_tensor(base_name) {
		fmt := resolve_raw_quant_format(w.meta.dtype, base_name) or { return none }
		bpw := if fmt == .fp32 {
			32
		} else if fmt == .fp8_e4m3 {
			8
		} else {
			16
		}
		return QuantTensorDesc{
			base_name:       base_name
			fmt:             fmt
			weight:          w
			bits_per_weight: bpw
		}
	}
	return none
}

fn resolve_raw_quant_format(dtype string, label string) ?QuantFormat {
	return match dtype {
		'F16' { QuantFormat.fp16 }
		fitq_decoded_dtype { QuantFormat.fp16 }
		exlr8_decoded_f16 { QuantFormat.fp16 }
		exlr8_decoded_f32 { QuantFormat.fp32 }
		'BF16' { QuantFormat.bf16 }
		'F8_E4M3' { QuantFormat.fp8_e4m3 }
		'F32' { QuantFormat.fp32 }
		// F64 exact tensors are host-widened via load_widened_f32; resolving them
		// to fp32 lets callers locate the tensor without any silent f16 staging.
		'F64' { QuantFormat.fp32 }
		'I32', 'I64', 'U8', 'U16', 'U32', 'I8', 'I16', 'BOOL' {
			eprintln('[loader] ERROR: unsupported tensor dtype "${dtype}" for ${label} (cannot label as fp16)')
			return none
		}
		else {
			eprintln('[loader] ERROR: unknown tensor dtype "${dtype}" for ${label}')
			return none
		}
	}
}

pub fn (m &ModelManifest) resolve_quant_tensor(base_name string) ?QuantTensorDesc {
	q := m.resolve_quant_tensor_meta(base_name) or { return none }
	if q.fmt == .nvfp4 {
		gs_loc := q.global_scale_loc or {
			eprintln('[loader] ERROR: missing weight_global_scale for NVFP4 tensor ${base_name}')
			return none
		}
		raw := m.read_tensor_bytes(gs_loc.meta.name) or {
			eprintln('[loader] ERROR: failed to read weight_global_scale ${gs_loc.meta.name}: ${err}')
			return none
		}
		if raw.len < 4 {
			eprintln('[loader] ERROR: truncated weight_global_scale ${gs_loc.meta.name}: ${raw.len}/4 bytes')
			return none
		}
		bits := binary.little_endian_u32(raw[..4])
		g_scale := *unsafe { &f32(&bits) }
		if math.is_nan(f64(g_scale)) || math.is_inf(f64(g_scale), 0) || g_scale <= f32(0.0) {
			eprintln('[loader] ERROR: invalid NVFP4 weight_global_scale=${g_scale} for ${base_name}')
			return none
		}
		return QuantTensorDesc{
			...q
			global_scale: g_scale
		}
	}
	return q
}

// --- FITQ container manifest integration (FORMAT.md §2-§5, §8.2) ---
//
// A FITQ model folder holds exactly one *.fitq file plus verified config/
// tokenizer/stats copies. The real model loader consumes a ModelManifest, so
// this builds a manifest view over decoded FITQ tensors:
//   * exact records keep their raw stored dtype/offset inside the .fitq payload
//     (host readers like A_log/dt_bias load them verbatim);
//   * packed/plain8/int8row/packedrow records are exposed as FITQ_DECODED F16
//     entries whose byte length is the decoded element count * 2; the model
//     weight loader decodes them through the FITQ core and binds the device
//     pointers before ShardLoader reads any raw bytes;
//   * routed experts are split into the engine's gate_proj/up_proj/down_proj
//     tensor names from the stacked FITQ gate_up/down records.

pub const fitq_decoded_dtype = 'FITQ_DECODED'

pub fn fitq_dir_has_weights(dir string) bool {
	if !os.is_dir(dir) {
		return false
	}
	entries := os.ls(dir) or {
		eprintln('[loader] WARN: fitq_dir_has_weights ls ${dir}: ${err}')
		return false
	}
	for e in entries {
		if e.to_lower().ends_with('.fitq') && os.is_file(os.join_path(dir, e)) {
			return true
		}
	}
	return false
}

pub fn fitq_manifest_is_fitq(m &ModelManifest) bool {
	for s in m.shards {
		if s.path.to_lower().ends_with('.fitq') {
			return true
		}
	}
	return false
}

// fitq_open re-opens the FITQ container backing a manifest (full header,
// integrity, layout and source-file validation runs inside the core parser).
pub fn (m &ModelManifest) fitq_open() !FitqFile {
	if !fitq_manifest_is_fitq(m) {
		return error('manifest is not FITQ-backed')
	}
	if m.dir.len > 0 && os.is_dir(m.dir) {
		return fitq_open_folder(m.dir)!
	}
	for s in m.shards {
		if s.path.to_lower().ends_with('.fitq') {
			return fitq_open_file(s.path)!
		}
	}
	return error('manifest is not FITQ-backed')
}

// fitq_validate_model_folder enforces the FITQ model-folder contract before a
// model may load: exactly one *.fitq (core fitq_open_folder), required
// config/tokenizer pairing, no partial/test weights, meta.source_files
// coverage of the required files, config.json hash binding and the
// fitq_stats.json sidecar.
pub fn fitq_validate_model_folder(dir string) !FitqFile {
	return fitq_validate_model_folder_impl(dir, true)!
}

fn fitq_validate_model_folder_impl(dir string, require_provenance bool) !FitqFile {
	if !os.is_dir(dir) {
		return error('FITQ model folder does not exist: ${dir}')
	}
	for req in ['config.json', 'tokenizer.json', 'tokenizer_config.json'] {
		if !os.is_file(os.join_path(dir, req)) {
			return error('FITQ model folder missing required ${req}: ${dir}')
		}
	}
	fitq_find_folder_file(dir)!
	f := fitq_open_folder(dir)!
	// Re-verify listed source files explicitly (open already checked them; this
	// guards callers that validate a folder after it was relocated/copied).
	fitq_validate_source_files(&f)!
	fitq_validate_runtime_contract(&f)!
	if f.has_partial {
		return error('FITQ file ${f.path} is a partial/test weights file and cannot be loaded as a model')
	}
	if require_provenance {
		if !f.has_source_files {
			return error('FITQ model folder meta.source_files is required for production loading')
		}
		for req in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'fitq_stats.json'] {
			if req !in f.source_files {
				return error('FITQ meta.source_files missing required folder file ${req}')
			}
		}
		if f.config_sha256.len == 0 {
			return error('FITQ meta.model.config_sha256 is required for production loading')
		}
	} else if f.has_source_files {
		for req in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'fitq_stats.json'] {
			if req !in f.source_files {
				return error('FITQ meta.source_files missing required folder file ${req}')
			}
		}
	}
	cfg_raw := os.read_file(os.join_path(dir, 'config.json'))!
	if f.config_sha256.len > 0 {
		got := sha256.sum(cfg_raw.bytes()).hex()
		if got != f.config_sha256 {
			return error('FITQ meta.model.config_sha256 ${f.config_sha256} != config.json sha256 ${got}')
		}
	}
	stats_raw := fitq_read_stats_sidecar(&f)!
	if stats_raw.len == 0 {
		return error('FITQ fitq_stats.json is empty')
	}
	if ent := f.source_files['fitq_stats.json'] {
		if u64(stats_raw.len) != ent.bytes {
			return error('FITQ fitq_stats.json size ${stats_raw.len} != meta.source_files entry ${ent.bytes}')
		}
		stats_hash := sha256.sum(stats_raw).hex()
		if stats_hash != ent.sha256 {
			return error('FITQ fitq_stats.json sha256 ${stats_hash} != meta.source_files entry ${ent.sha256}')
		}
	} else if require_provenance {
		return error('FITQ fitq_stats.json is not hash-bound in meta.source_files')
	}
	stats_root := json2.decode[json2.Any](stats_raw.bytestr()) or {
		return error('FITQ fitq_stats.json is not valid JSON: ${err}')
	}
	stats_obj := json_as_object(stats_root, 'fitq_stats.json')!
	if 'stats' !in stats_obj {
		return error('FITQ fitq_stats.json missing required stats key')
	}
	return f
}

fn fitq_decoded_element_count(shape []i64, name string) !u64 {
	if shape.len == 0 {
		return error('FITQ tensor ${name} has empty shape')
	}
	mut n := u64(1)
	for d in shape {
		if d <= 0 {
			return error('FITQ tensor ${name} has non-positive dimension ${d}')
		}
		if n > (~u64(0)) / u64(d) {
			return error('FITQ tensor ${name} element count overflow')
		}
		n *= u64(d)
	}
	return n
}

fn fitq_exact_byte_size(dtype string) !u64 {
	return match dtype {
		'F8_E4M3', 'F8_E5M2', 'I8', 'U8', 'BOOL' { u64(1) }
		'F16', 'BF16', 'U16', 'I16' { u64(2) }
		'F32', 'U32', 'I32' { u64(4) }
		'F64', 'U64', 'I64' { u64(8) }
		else { return error('FITQ exact tensor has unknown dtype ${dtype}') }
	}
}

// fitq_validate_runtime_contract is the loader-boundary cross-check applied
// before a FITQ manifest is trusted. It re-derives the header contract from
// the raw container, validates representative tensor decoders (q/int8/signs/
// bf16/original-basis finiteness, codec kS, input-rotation round trip) and
// verifies single-part tensor hashes through the range helper. Every failure
// aborts model/drafter load instead of silently proceeding on corrupt data.
pub const fitq_validate_decode_cap = u64(4_000_000)

fn fitq_validate_runtime_contract(f &FitqFile) ! {
	if !f.src.is_buffer {
		if detect_container_format_strict(f.path)! != .fitq {
			return error('FITQ runtime validation: ${f.path} is not a FITQ container')
		}
		version_on_disk := fitq_detect_container_version_path(f.path)!
		if version_on_disk != f.container_version {
			return error('FITQ runtime validation: prefix version ${version_on_disk} != opened container version ${f.container_version}')
		}
	}
	header_raw := f.src.read_range(16, f.header_len)!
	mut text_len := header_raw.len
	for text_len > 0 && header_raw[text_len - 1] == u8(0x20) {
		text_len--
	}
	doc := fitq_json_parse(header_raw[..text_len].bytestr())!
	root_idx := doc.root
	if doc.node(root_idx).kind != .objv {
		return error('FITQ runtime validation: header root is not a JSON object')
	}
	ver_idx := doc.obj_get(root_idx, 'version') or {
		return error('FITQ runtime validation: header missing version')
	}
	ver := fitq_json_u64(&doc.nodes[ver_idx])!
	if ver != u64(f.container_version) {
		return error('FITQ runtime validation: JSON version ${ver} != container version ${f.container_version}')
	}
	tensors_idx := doc.obj_get(root_idx, 'tensors') or {
		return error('FITQ runtime validation: header missing tensors object')
	}
	tensors_node := doc.node(tensors_idx)
	if tensors_node.kind != .objv {
		return error('FITQ runtime validation: header tensors is not an object')
	}
	for name in f.tensor_names {
		info := f.tensors[name]
		if name !in tensors_node.obj {
			return error('FITQ runtime validation: tensor ${name} missing from raw header')
		}
		t_node_idx := tensors_node.obj[name]
		shape_idx := doc.obj_get(t_node_idx, 'shape') or {
			return error('FITQ runtime validation: tensor ${name} missing raw shape')
		}
		shape_node := doc.node(shape_idx)
		if shape_node.kind != .arrv || shape_node.arr.len != info.shape.len {
			return error('FITQ runtime validation: tensor ${name} shape arity mismatch')
		}
		for i, dim_idx in shape_node.arr {
			dim := fitq_json_i64(&doc.nodes[dim_idx])!
			if dim != info.shape[i] {
				return error('FITQ runtime validation: tensor ${name} shape[${i}] ${dim} != ${info.shape[i]}')
			}
		}
	}

	mut smallest := ''
	mut smallest_elems := u64(0xffffffffffffffff)
	mut quantized := ''
	mut exact_bf16 := ''
	mut signs_rec := ''
	mut rotated_rec := ''
	mut single_part_rec := ''
	mut code_rec := ''
	for name in f.tensor_names {
		info := f.tensors[name]
		mut elems := u64(1)
		for d in info.shape {
			if d > 0 {
				ud := u64(d)
				if elems > ~u64(0) / ud {
					return error('FITQ runtime validation: ${name} element count overflows u64')
				}
				elems *= ud
			}
		}
		if info.kind != .signs && (smallest.len == 0 || elems < smallest_elems) {
			smallest = name
			smallest_elems = elems
		}
		if info.kind != .exact && info.kind != .signs && quantized.len == 0 {
			quantized = name
		}
		if info.kind == .exact && info.dtype == 'BF16' && exact_bf16.len == 0 {
			exact_bf16 = name
		}
		if info.kind == .signs && signs_rec.len == 0 {
			signs_rec = name
		}
		if (info.rot_in > 1 || info.rot_out > 1) && rotated_rec.len == 0 {
			rotated_rec = name
		}
		if info.parts.len == 1 && single_part_rec.len == 0 {
			single_part_rec = name
		}
		if info.has_code && code_rec.len == 0 {
			code_rec = name
		}
	}

	if code_rec.len > 0 {
		info := f.tensors[code_rec]
		ks := fitq_code_ks(info.code)
		if ks <= 0 || info.ks != ks {
			return error('FITQ runtime validation: ${code_rec} codec kS ${info.ks} != code table ${ks}')
		}
	}
	if signs_rec.len > 0 && u64(f.tensors[signs_rec].n) <= fitq_validate_decode_cap {
		info := f.tensors[signs_rec]
		signs := fitq_decode_tensor_signs(f, signs_rec)!
		if signs.len != info.n {
			return error('FITQ runtime validation: ${signs_rec} sign count ${signs.len} != ${info.n}')
		}
	}
	if quantized.len > 0 {
		info := f.tensors[quantized]
		elems := fitq_decoded_element_count(info.shape, quantized)!
		if elems <= fitq_validate_decode_cap {
			q := fitq_decode_tensor_q(f, quantized)!
			if u64(q.len) != elems {
				return error('FITQ runtime validation: ${quantized} q length ${q.len} != ${elems}')
			}
			iv := fitq_decode_tensor_int8(f, quantized)!
			if iv.len != q.len {
				return error('FITQ runtime validation: ${quantized} int8 length ${iv.len} != ${q.len}')
			}
		}
	}
	if exact_bf16.len > 0 {
		info := f.tensors[exact_bf16]
		elems := fitq_decoded_element_count(info.shape, exact_bf16)!
		if elems <= fitq_validate_decode_cap {
			bf := fitq_decode_tensor_bf16_bits(f, exact_bf16)!
			if u64(bf.len) != elems {
				return error('FITQ runtime validation: ${exact_bf16} bf16 length ${bf.len} != ${elems}')
			}
		}
	}
	if single_part_rec.len > 0 {
		info := f.tensors[single_part_rec]
		for _, part in info.parts {
			got := f.src.hash_range(f.payload_offset + part.offset, part.nbytes)!
			want := f.tensor_sha256[single_part_rec]
			if got != want {
				return error('FITQ runtime validation: ${single_part_rec} range sha256 ${got} != ${want}')
			}
		}
	}
	if smallest.len > 0 && smallest_elems <= u64(4_000_000) {
		vals := fitq_decode_tensor_f32(f, smallest)!
		if !fitq_f32_finite(vals) {
			return error('FITQ runtime validation: ${smallest} decoded values contain NaN/Inf')
		}
	}
	if rotated_rec.len > 0 {
		info := f.tensors[rotated_rec]
		mut elems := u64(1)
		for d in info.shape {
			if d > 0 {
				ud := u64(d)
				if elems > ~u64(0) / ud {
					return error('FITQ runtime validation: ${rotated_rec} element count overflows u64')
				}
				elems *= ud
			}
		}
		if info.shape.len == 2 && info.rot_in > 1 && elems <= u64(4_000_000) {
			k := int(info.shape[1])
			vals := fitq_decode_tensor_f32(f, rotated_rec)!
			if vals.len < k {
				return error('FITQ runtime validation: ${rotated_rec} decoded row shorter than ${k}')
			}
			if info.sign_in.len == 0 {
				return error('FITQ runtime validation: ${rotated_rec} rotated input has no sign_in record')
			}
			signs := fitq_decode_tensor_signs(f, info.sign_in)!
			if signs.len != k {
				return error('FITQ runtime validation: ${rotated_rec} sign_in length ${signs.len} != ${k}')
			}
			row := vals[..k].clone()
			rot := fitq_rotate_vector(row, info.rot_in, signs)!
			back := fitq_inverse_rotate_vector(rot, info.rot_in, signs)!
			if !fitq_f32_finite(back) {
				return error('FITQ runtime validation: ${rotated_rec} rotation round trip is non-finite')
			}
			for i in 0 .. k {
				diff := if back[i] > row[i] { back[i] - row[i] } else { row[i] - back[i] }
				scale := if row[i] < 0 { -row[i] } else { row[i] }
				limit := f32(1e-3) * (if scale > 1.0 { scale } else { f32(1.0) })
				if diff > limit {
					return error('FITQ runtime validation: ${rotated_rec} rotation round trip diverged at ${i}: ${diff} > ${limit}')
				}
			}
		}
	}
}

pub fn load_fitq_model_manifest(dir string) !ModelManifest {
	return load_fitq_model_manifest_impl(dir, true)!
}

fn load_fitq_model_manifest_impl(dir string, require_provenance bool) !ModelManifest {
	cfg := load_model_config(dir)!
	f := fitq_validate_model_folder_impl(dir, require_provenance)!
	if f.has_meta_model && f.model_type.len > 0 && cfg.model_type != f.model_type {
		return error('FITQ meta.model.model_type ${f.model_type} != config.json model_type ${cfg.model_type}')
	}
	tensor_names := fitq_enumerate(&f)
	exp_mod := f.names.experts
	ple_prefix := fitq_ple_prefix(&f)
	mut tensors := map[string]TensorMeta{}
	for name in tensor_names {
		info := fitq_tensor(&f, name) or { return error('FITQ tensor ${name} missing from parser map') }
		if info.kind == .signs {
			continue
		}
		// PLE ngram table records are decoded separately by PleTable (memory
		// resident rows) and must not enter the weight arena plan.
		if ple_prefix.len > 0 && name.starts_with(ple_prefix + '.') {
			continue
		}
		// Expert records are exposed only through the engine's per-matrix
		// names (gate_proj/up_proj/down_proj) added below; keeping the stacked
		// record too would double the weight-arena plan.
		if exp_mod.len > 0 && name.contains('.${exp_mod}.')
			&& (name.ends_with('.gate_up') || name.ends_with('.down')) {
			continue
		}
		if info.kind == .exact {
			// Exact records keep their stored dtype and raw payload offset/length.
			// Host readers and the preloader consume the exact bytes; nothing is
			// silently narrowed to f16.
			part := info.parts['data'] or { return error('FITQ exact tensor ${name} missing data part') }
			if info.dtype.len == 0 {
				return error('FITQ exact tensor ${name} has empty dtype')
			}
			bpe := fitq_exact_byte_size(info.dtype)!
			elems := fitq_decoded_element_count(info.shape, name)!
			want := elems * bpe
			if u64(part.nbytes) != want {
				return error('FITQ exact tensor ${name} byte length ${part.nbytes} != ${want} (${info.dtype})')
			}
			if part.nbytes > u64(0x7fffffff) {
				return error('FITQ exact tensor ${name} size exceeds 2 GiB read cap')
			}
			tensors[name] = TensorMeta{
				name:   name
				dtype:  info.dtype
				shape:  info.shape.clone()
				offset: part.offset
				length: part.nbytes
			}
			continue
		}
		// Quantized records are exposed as decoded original-basis F16 entries
		// with byte length element_count * 2; fitq_preload_weights binds them.
		elems := fitq_decoded_element_count(info.shape, name)!
		if elems > (u64(0x7fffffff) / 2) {
			return error('FITQ tensor ${name} decoded f16 size exceeds 2 GiB read cap')
		}
		tensors[name] = TensorMeta{
			name:   name
			dtype:  fitq_decoded_dtype
			shape:  info.shape.clone()
			offset: u64(0)
			length: elems * 2
		}
	}
	// Split routed expert records (gate_up [2I,D], down [D,I]) into the engine's
	// per-matrix names. Only added when the source file does not already carry
	// the split name explicitly.
	if exp_mod.len > 0 {
		mut split_adds := map[string]TensorMeta{}
		for name in tensor_names {
			info := fitq_tensor(&f, name) or { continue }
			if info.kind == .signs {
				continue
			}
			if ple_prefix.len > 0 && name.starts_with(ple_prefix + '.') {
				continue
			}
			marker := '.${exp_mod}.'
			if !name.contains(marker) {
				continue
			}
			if name.ends_with('.gate_up') {
				base := name[..name.len - '.gate_up'.len]
				if info.shape.len != 2 || info.shape[0] % 2 != 0 {
					return error('FITQ expert gate_up tensor ${name} shape ${info.shape} is not [2I, D]')
				}
				i_dim := info.shape[0] / 2
				half_shape := [i_dim, info.shape[1]]
				half_elems := fitq_decoded_element_count(half_shape, name)!
				if info.kind == .exact {
					part := info.parts['data'] or { return error('FITQ exact expert tensor ${name} missing data part') }
					bpe := fitq_exact_byte_size(info.dtype)!
					half_bytes := half_elems * bpe
					if half_bytes > u64(0x7fffffff) {
						return error('FITQ expert tensor ${name} exact half size exceeds 2 GiB read cap')
					}
					row_bytes := u64(info.shape[1]) * bpe
					for suffix in ['gate_proj', 'up_proj'] {
						eng := '${base}.${suffix}.weight'
						if eng !in tensors && eng !in split_adds {
							off := if suffix == 'gate_proj' { part.offset } else { part.offset + u64(i_dim) * row_bytes }
							split_adds[eng] = TensorMeta{
								name:   eng
								dtype:  info.dtype
								shape:  half_shape.clone()
								offset: off
								length: half_bytes
							}
						}
					}
				} else {
					if half_elems > (u64(0x7fffffff) / 2) {
						return error('FITQ expert tensor ${name} decoded f16 size exceeds 2 GiB read cap')
					}
					for suffix in ['gate_proj', 'up_proj'] {
						eng := '${base}.${suffix}.weight'
						if eng !in tensors && eng !in split_adds {
							split_adds[eng] = TensorMeta{
								name:   eng
								dtype:  fitq_decoded_dtype
								shape:  half_shape.clone()
								offset: u64(0)
								length: half_elems * 2
							}
						}
					}
				}
			} else if name.ends_with('.down') {
				base := name[..name.len - '.down'.len]
				eng := '${base}.down_proj.weight'
				if eng !in tensors && eng !in split_adds {
					if info.kind == .exact {
						part := info.parts['data'] or { return error('FITQ exact expert tensor ${name} missing data part') }
						split_adds[eng] = TensorMeta{
							name:   eng
							dtype:  info.dtype
							shape:  info.shape.clone()
							offset: part.offset
							length: part.nbytes
						}
					} else {
						elems := fitq_decoded_element_count(info.shape, name)!
						if elems > (u64(0x7fffffff) / 2) {
							return error('FITQ expert tensor ${name} decoded f16 size exceeds 2 GiB read cap')
						}
						split_adds[eng] = TensorMeta{
							name:   eng
							dtype:  fitq_decoded_dtype
							shape:  info.shape.clone()
							offset: u64(0)
							length: elems * 2
						}
					}
				}
			}
		}
		for k, v in split_adds {
			tensors[k] = v
		}
	}
	mut total_bytes := u64(0)
	for _, tm in tensors {
		total_bytes += tm.length
	}
	shard := SafetensorsFile{
		path:        f.path
		header_size: f.header_len
		data_offset: f.payload_offset
		tensors:     tensors
		metadata:    {
			'fitq':                '1'
			'fitq_weights_sha256': f.weights_sha256
			'fitq_snapshot':       f.snapshot
		}
	}
	ple_path := if ple_prefix.len > 0 { f.path } else { '' }
	tmp := ModelManifest{
		dir:         dir
		cfg:         cfg
		shards:      [shard]
		total_bytes: total_bytes
		ple_path:    ple_path
	}
	idx := tmp.build_tensor_index()
	return ModelManifest{
		dir:          dir
		cfg:          cfg
		shards:       [shard]
		total_bytes:  total_bytes
		tensor_index: idx
		ple_path:     ple_path
	}
}

// load_fitq_drafter_manifest builds the weight manifest for a standalone FITQ
// drafter folder (config.json + exactly one *.fitq with meta.drafter). Drafter
// folders are not model folders: tokenizer/tokenizer_config are not required and
// PLE/expert splitting does not apply.
pub fn load_fitq_drafter_manifest(dir string) !ModelManifest {
	if !os.is_dir(dir) {
		return error('FITQ drafter folder does not exist: ${dir}')
	}
	if !os.is_file(os.join_path(dir, 'config.json')) {
		return error('FITQ drafter folder missing config.json: ${dir}')
	}
	fitq_find_folder_file(dir)!
	f := fitq_open_folder(dir)!
	fitq_validate_source_files(&f)!
	fitq_validate_runtime_contract(&f)!
	if !f.has_drafter {
		return error('FITQ drafter folder ${dir} has no meta.drafter pairing block')
	}
	if f.has_partial {
		return error('FITQ file ${f.path} is a partial/test weights file and cannot load as a drafter')
	}
	if f.has_source_files && 'config.json' !in f.source_files {
		return error('FITQ drafter meta.source_files missing config.json')
	}
	mut tensors := map[string]TensorMeta{}
	for name in fitq_enumerate(&f) {
		info := fitq_tensor(&f, name) or { return error('FITQ drafter tensor ${name} missing from parser map') }
		if info.kind == .signs {
			continue
		}
		if info.kind == .exact {
			part := info.parts['data'] or { return error('FITQ exact drafter tensor ${name} missing data part') }
			if part.nbytes == 0 {
				return error('FITQ exact drafter tensor ${name} has zero-length data part')
			}
			if part.nbytes > u64(0x7fffffff) {
				return error('FITQ exact drafter tensor ${name} size ${part.nbytes} exceeds 2 GiB read cap')
			}
			if info.dtype.len == 0 {
				return error('FITQ exact drafter tensor ${name} has empty dtype')
			}
			tensors[name] = TensorMeta{
				name:   name
				dtype:  info.dtype
				shape:  info.shape.clone()
				offset: part.offset
				length: part.nbytes
			}
		} else {
			elems := fitq_decoded_element_count(info.shape, name)!
			if elems > (u64(0x7fffffff) / 2) {
				return error('FITQ drafter tensor ${name} decoded f16 size exceeds 2 GiB read cap')
			}
			tensors[name] = TensorMeta{
				name:   name
				dtype:  fitq_decoded_dtype
				shape:  info.shape.clone()
				offset: u64(0)
				length: elems * 2
			}
		}
	}
	if tensors.len == 0 {
		return error('FITQ drafter ${f.path} has no loadable tensors')
	}
	mut total_bytes := u64(0)
	for _, tm in tensors {
		total_bytes += tm.length
	}
	shard := SafetensorsFile{
		path:        f.path
		header_size: f.header_len
		data_offset: f.payload_offset
		tensors:     tensors
		metadata:    {
			'fitq':                '1'
			'fitq_weights_sha256': f.weights_sha256
			'fitq_snapshot':       f.snapshot
		}
	}
	tmp := ModelManifest{
		dir:         dir
		shards:      [shard]
		total_bytes: total_bytes
	}
	idx := tmp.build_tensor_index()
	return ModelManifest{
		dir:          dir
		shards:       [shard]
		total_bytes:  total_bytes
		tensor_index: idx
	}
}

// FitqDecodePlan maps an engine tensor name to its backing FITQ record and
// row range. split=false means the whole record decodes directly.
pub struct FitqDecodePlan {
pub:
	record    string
	first_row int
	num_rows  int
	split     bool
}

pub fn fitq_decode_plan(f &FitqFile, engine_name string) !FitqDecodePlan {
	if _ := fitq_tensor(f, engine_name) {
		return FitqDecodePlan{
			record:    engine_name
			first_row: 0
			num_rows:  0
			split:     false
		}
	}
	if engine_name.ends_with('.gate_proj.weight') {
		base := engine_name[..engine_name.len - '.gate_proj.weight'.len]
		rec := '${base}.gate_up'
		if info := fitq_tensor(f, rec) {
			if info.shape.len != 2 || info.shape[0] % 2 != 0 {
				return error('FITQ expert record ${rec} is not stacked [2I, D]')
			}
			return FitqDecodePlan{
				record:    rec
				first_row: 0
				num_rows:  int(info.shape[0] / 2)
				split:     true
			}
		}
	}
	if engine_name.ends_with('.up_proj.weight') {
		base := engine_name[..engine_name.len - '.up_proj.weight'.len]
		rec := '${base}.gate_up'
		if info := fitq_tensor(f, rec) {
			if info.shape.len != 2 || info.shape[0] % 2 != 0 {
				return error('FITQ expert record ${rec} is not stacked [2I, D]')
			}
			half := int(info.shape[0] / 2)
			return FitqDecodePlan{
				record:    rec
				first_row: half
				num_rows:  half
				split:     true
			}
		}
	}
	if engine_name.ends_with('.down_proj.weight') {
		base := engine_name[..engine_name.len - '.down_proj.weight'.len]
		rec := '${base}.down'
		if _ := fitq_tensor(f, rec) {
			return FitqDecodePlan{
				record:    rec
				first_row: 0
				num_rows:  0
				split:     false
			}
		}
	}
	return error('FITQ: no record or expert split maps to engine tensor ${engine_name}')
}

// fitq_validate_drafter_pair enforces §4.2.4 pairing rules between a target
// model folder and a standalone FITQ drafter folder.
pub fn fitq_validate_drafter_pair(target_dir string, drafter_dir string) ! {
	target := fitq_open_folder(target_dir)!
	fitq_validate_source_files(&target)!
	fitq_validate_runtime_contract(&target)!
	drafter := fitq_open_folder(drafter_dir)!
	fitq_validate_source_files(&drafter)!
	fitq_validate_runtime_contract(&drafter)!
	fitq_check_drafter(&drafter, &target)!
}
