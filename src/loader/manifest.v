module loader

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
		'BF16' { QuantFormat.bf16 }
		'F8_E4M3' { QuantFormat.fp8_e4m3 }
		'F32' { QuantFormat.fp32 }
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
