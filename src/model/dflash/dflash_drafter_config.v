module dflash

import json2
import loader.runtime
import math
import os

const dflash_max_i32 = 2147483647

fn json_strict_int(val json2.Any, label string, min_val int) !int {
	match val {
		i8, i16, i32, int, u8, u16 {
			v := val.int()
			if v < min_val {
				return error('dflash config field "${label}" must be >= ${min_val}, got ${v}')
			}
			return v
		}
		i64 {
			if val < i64(min_val) || val > i64(dflash_max_i32) {
				return error('dflash config field "${label}" out of range (${min_val}..${dflash_max_i32}), got ${val}')
			}
			return int(val)
		}
		u32, u64 {
			uv := val.u64()
			if uv < u64(min_val) || uv > u64(dflash_max_i32) {
				return error('dflash config field "${label}" out of range (${min_val}..${dflash_max_i32}), got ${uv}')
			}
			return int(uv)
		}
		f32, f64 {
			f := val.f64()
			if math.is_nan(f) || math.is_inf(f, 0) || math.trunc(f) != f {
				return error('dflash config field "${label}" must be a strict integer, got ${f}')
			}
			if f < f64(min_val) || f > f64(dflash_max_i32) {
				return error('dflash config field "${label}" out of range (${min_val}..${dflash_max_i32}), got ${f}')
			}
			return int(f)
		}
		else {
			return error('dflash config field "${label}" must be a strict integer')
		}
	}
}

fn json_int_fallback(sub map[string]json2.Any, root map[string]json2.Any, key string, def int) !int {
	if key in sub {
		v := (sub[key] or { return error('dflash config field "${key}" is missing value') }).int()
		if v <= 0 {
			return error('dflash config field "${key}" must be > 0, got ${v}')
		}
		return v
	}
	if key in root {
		v := (root[key] or { return error('dflash config field "${key}" is missing value') }).int()
		if v <= 0 {
			return error('dflash config field "${key}" must be > 0, got ${v}')
		}
		return v
	}
	return def
}

fn json_f32_fallback(sub map[string]json2.Any, root map[string]json2.Any, key string, def f32) !f32 {
	if key in sub {
		v := (sub[key] or { return error('dflash config field "${key}" is missing value') }).f32()
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) || v <= 0.0 {
			return error('dflash config field "${key}" must be finite > 0, got ${v}')
		}
		return v
	}
	if key in root {
		v := (root[key] or { return error('dflash config field "${key}" is missing value') }).f32()
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) || v <= 0.0 {
			return error('dflash config field "${key}" must be finite > 0, got ${v}')
		}
		return v
	}
	return def
}

fn json_nested_f32(m map[string]json2.Any, parent_key string, child_key string) f32 {
	if parent_key in m {
		nested := (m[parent_key] or { return f32(0.0) }).as_map()
		if child_key in nested {
			v := (nested[child_key] or { json2.Any(f32(0.0)) }).f32()
			if v > 0.0 {
				return v
			}
		}
	}
	return f32(0.0)
}

fn json_rope_theta_fallback(sub map[string]json2.Any, root map[string]json2.Any, def f32) f32 {
	if 'rope_theta' in sub {
		v := (sub['rope_theta'] or { json2.Any(def) }).f32()
		if v > 0.0 {
			return v
		}
	}
	if 'rope_theta' in root {
		v := (root['rope_theta'] or { json2.Any(def) }).f32()
		if v > 0.0 {
			return v
		}
	}
	for pk in ['rope_parameters', 'rope_scaling'] {
		v_sub := json_nested_f32(sub, pk, 'rope_theta')
		if v_sub > 0.0 {
			return v_sub
		}
		v_root := json_nested_f32(root, pk, 'rope_theta')
		if v_root > 0.0 {
			return v_root
		}
	}
	return def
}

pub fn dflash_conv_dyn_dim(hidden_size int, conv_group_size int, conv_kernel_size int) int {
	if hidden_size <= 0 || conv_kernel_size <= 0 {
		return 0
	}
	g_sz := if conv_group_size > 0 { conv_group_size } else { 16 }
	groups := hidden_size / g_sz
	return 2 * groups * conv_kernel_size
}

pub fn dflash_prefill_ring_window(start_pos int, rows int, cap int) (int, int, int) {
	if rows <= 0 {
		return 0, 0, start_pos
	}
	if cap > 0 && rows > cap {
		skip := rows - cap
		return cap, skip, start_pos + skip
	}
	return rows, 0, start_pos
}

pub fn parse_dflash_config_json(txt string, host_pinned_codebooks bool) !DFlashConfig {
	root := json2.decode[json2.Any](txt)!.as_map()
	sub := if 'dflash_config' in root {
		root['dflash_config'] or { json2.Any(root) }.as_map()
	} else {
		root
	}
	model_type := (root['model_type'] or { json2.Any('') }).str().to_lower()
	drafter_type := (sub['drafter_type'] or { json2.Any('') }).str().to_lower()
	archs := (root['architectures'] or { json2.Any([]json2.Any{}) }).as_array()
	mut arch_lower := ''
	if archs.len > 0 {
		arch_lower = archs[0].str().to_lower()
	}
	has_hfd := 'hfd' in root || 'hfd_metadata' in root || 'hfd' in sub
	if !has_hfd && model_type.len == 0 && drafter_type.len == 0 && arch_lower.len == 0
		&& 'dflash_config' !in root {
		return error('dflash config missing required identifier (model_type, drafter_type, architectures, or dflash_config)')
	}
	kind := if has_hfd || model_type.contains('dfly') || drafter_type.contains('dfly')
		|| arch_lower.contains('dfly') {
		'dfly2'
	} else {
		'dflash2'
	}
	hidden_size := json_int_fallback(sub, root, 'hidden_size', 2048)!
	num_heads := json_int_fallback(sub, root, 'num_attention_heads', 16)!
	num_kv_heads := json_int_fallback(sub, root, 'num_key_value_heads', 4)!
	if num_heads >= num_kv_heads && num_heads % num_kv_heads != 0 {
		return error('dflash config invalid head ratio: num_attention_heads (${num_heads}) not divisible by num_key_value_heads (${num_kv_heads})')
	}
	default_hd := if num_heads > 0 && hidden_size >= num_heads {
		hidden_size / num_heads
	} else {
		128
	}
	head_dim := json_int_fallback(sub, root, 'head_dim', default_hd)!
	inter_default := hidden_size * 3
	inter_size := json_int_fallback(sub, root, 'intermediate_size', inter_default)!
	mut target_ids := []int{}
	raw_ids := if 'target_layer_ids' in sub {
		(sub['target_layer_ids'] or { json2.Any([]json2.Any{}) }).as_array()
	} else {
		(root['target_layer_ids'] or { json2.Any([]json2.Any{}) }).as_array()
	}
	mut seen_lids := map[int]bool{}
	for id_any in raw_ids {
		lid := json_strict_int(id_any, 'target_layer_ids[]', 0)!
		if lid in seen_lids {
			return error('dflash config duplicate target_layer_id: ${lid}')
		}
		seen_lids[lid] = true
		target_ids << lid
	}
	has_explicit_num_layers := 'num_hidden_layers' in sub || 'num_hidden_layers' in root
	num_layers := if 'num_hidden_layers' in sub {
		json_strict_int(sub['num_hidden_layers'] or {
			return error('dflash config field "num_hidden_layers" is missing value')
		}, 'num_hidden_layers', 1)!
	} else if 'num_hidden_layers' in root {
		json_strict_int(root['num_hidden_layers'] or {
			return error('dflash config field "num_hidden_layers" is missing value')
		}, 'num_hidden_layers', 1)!
	} else {
		5
	}
	// Follow the same sub -> root precedence as target_layer_ids and json_*_fallback:
	// when dflash_config defines layer_types it overrides root; otherwise fall back to root.
	if 'layer_types' in sub || 'layer_types' in root {
		raw_lt := if 'layer_types' in sub {
			sub['layer_types'] or {
				return error('dflash config field "layer_types" is missing value')
			}
		} else {
			root['layer_types'] or {
				return error('dflash config field "layer_types" is missing value')
			}
		}
		if raw_lt !is []json2.Any {
			return error('dflash config field "layer_types" must be an array of strings')
		}
		lt_arr := raw_lt.as_array()
		if has_explicit_num_layers && lt_arr.len != num_layers {
			return error('dflash config layer_types length (${lt_arr.len}) must match num_hidden_layers (${num_layers})')
		}
		mut has_full := false
		mut has_swa := false
		for idx, item in lt_arr {
			lt := match item {
				string { item.trim_space().to_lower() }
				else { return error('dflash config field "layer_types[${idx}]" must be a string') }
			}
			match lt {
				'full_attention' {
					has_full = true
				}
				'sliding_attention', 'sliding_window', 'sliding_window_attention', 'local_attention',
				'swa' {
					has_swa = true
				}
				else {
					return error('dflash config unsupported layer_types[${idx}]: "${lt}"')
				}
			}
		}
		if has_swa && has_full {
			return error('dflash config mixed sliding_window and full_attention layer_types are not supported until multi-group draft KV and per-layer is_causal are wired')
		}
	}
	return DFlashConfig{
		active:                true
		kind:                  kind
		num_hidden_layers:     num_layers
		hidden_size:           hidden_size
		intermediate_size:     inter_size
		num_attention_heads:   num_heads
		num_key_value_heads:   num_kv_heads
		head_dim:              head_dim
		sliding_window:        json_int_fallback(sub, root, 'sliding_window', 2048)!
		rope_theta:            json_rope_theta_fallback(sub, root, f32(10000.0))
		rms_norm_eps:          json_f32_fallback(sub, root, 'rms_norm_eps', f32(1e-6))!
		block_size:            json_int_fallback(sub, root, 'block_size', 8)!
		conv_group_size:       json_int_fallback(sub, root, 'conv_group_size', 16)!
		conv_kernel_size:      json_int_fallback(sub, root, 'conv_kernel_size', 2)!
		mask_token_id:         json_int_fallback(sub, root, 'mask_token_id', 248077)!
		selector_rank:         json_int_fallback(sub, root, 'selector_rank', 256)!
		selector_top_k:        json_int_fallback(sub, root, 'selector_top_k', 16)!
		vocab_size:            json_int_fallback(sub, root, 'vocab_size', 248320)!
		target_layer_ids:      target_ids
		host_pinned_codebooks: host_pinned_codebooks
	}
}

// validate_dflash_target_taps checks target_layer_ids bounds/uniqueness against
// target_num_layers (when > 0) and validates fc.weight input width against
// n_taps * hidden_size when fc_shape is known.
pub fn validate_dflash_target_taps(cfg DFlashConfig, fc_shape []i64, target_num_layers int) ! {
	if cfg.hidden_size <= 0 {
		return error('dflash config hidden_size must be > 0, got ${cfg.hidden_size}')
	}
	if cfg.target_layer_ids.len > 0 {
		mut seen := map[int]bool{}
		for lid in cfg.target_layer_ids {
			if lid < 0 {
				return error('dflash config invalid negative target_layer_id: ${lid}')
			}
			if target_num_layers > 0 && lid >= target_num_layers {
				return error('dflash config target_layer_id ${lid} >= target_num_layers ${target_num_layers}')
			}
			if lid in seen {
				return error('dflash config duplicate target_layer_id: ${lid}')
			}
			seen[lid] = true
		}
	}
	if fc_shape.len > 0 {
		if fc_shape.len != 2 {
			return error('dflash fc.weight must be 2D [hidden_size, n_taps * hidden_size], got rank ${fc_shape.len}')
		}
		if fc_shape[0] != i64(cfg.hidden_size) {
			return error('dflash fc.weight output_size mismatch: got ${fc_shape[0]}, expected ${cfg.hidden_size}')
		}
		n_taps := if cfg.target_layer_ids.len > 0 { cfg.target_layer_ids.len } else { 5 }
		if i64(n_taps) > i64(dflash_max_i32) / i64(cfg.hidden_size) {
			return error('dflash fc.weight expected input_size overflows i32 (n_taps=${n_taps} * hidden_size=${cfg.hidden_size})')
		}
		fc_in := fc_shape[1]
		expected_in := i64(n_taps) * i64(cfg.hidden_size)
		if fc_in != expected_in {
			return error('dflash fc.weight input_size mismatch: got ${fc_in}, expected ${expected_in} (n_taps=${n_taps} * hidden_size=${cfg.hidden_size})')
		}
	}
}

pub fn load_dflash_drafter(dir string, host_pinned_codebooks bool) !DFlashDrafter {
	trimmed := dir.trim_space()
	if trimmed.len == 0 {
		return DFlashDrafter{}
	}
	cfg_path := os.join_path(trimmed, 'config.json')
	txt := os.read_file(cfg_path) or {
		return error('load_dflash_drafter: failed to read ${cfg_path}: ${err}')
	}
	root := json2.decode[json2.Any](txt)!.as_map()
	sub := if 'dflash_config' in root {
		root['dflash_config'] or { json2.Any(root) }.as_map()
	} else {
		root
	}
	for req_key in ['num_hidden_layers', 'hidden_size', 'block_size'] {
		if req_key !in sub && req_key !in root {
			return error('load_dflash_drafter: ${cfg_path} missing required field "${req_key}"')
		}
	}
	mut cfg := parse_dflash_config_json(txt, host_pinned_codebooks)!
	if cfg.kind != 'dfly2' {
		entries := os.ls(trimmed) or {
			return error('load_dflash_drafter: failed to list ${trimmed}: ${err}')
		}
		for entry in entries {
			if entry.to_lower().ends_with('.hfd') {
				cfg = DFlashConfig{
					...cfg
					kind: 'dfly2'
				}
				break
			}
		}
	}
	manifest := if runtime.fitq_dir_has_weights(trimmed) {
		runtime.load_fitq_drafter_manifest(trimmed)!
	} else {
		runtime.load_model_manifest(trimmed)!
	}
	mut target_num_layers := 0
	for tn_key in ['target_num_layers', 'target_num_hidden_layers'] {
		if tn_key in sub {
			v := json_strict_int(sub[tn_key] or { json2.Any(json2.Null{}) }, tn_key, 1)!
			if target_num_layers > 0 && target_num_layers != v {
				return error('load_dflash_drafter: ${cfg_path} conflicting layer count for "${tn_key}": ${v} != ${target_num_layers}')
			}
			target_num_layers = v
		}
		if tn_key in root {
			v := json_strict_int(root[tn_key] or { json2.Any(json2.Null{}) }, tn_key, 1)!
			if target_num_layers > 0 && target_num_layers != v {
				return error('load_dflash_drafter: ${cfg_path} conflicting layer count for "${tn_key}": ${v} != ${target_num_layers}')
			}
			target_num_layers = v
		}
	}
	mut fc_shape := []i64{}
	for fc_name in ['fc.weight', 'model.fc.weight'] {
		if loc := manifest.tensor_index[fc_name] {
			fc_shape = loc.meta.shape.clone()
			break
		}
	}
	if cfg.target_layer_ids.len > 0 || target_num_layers > 0 || fc_shape.len > 0 {
		validate_dflash_target_taps(cfg, fc_shape, target_num_layers)!
	}
	mut tap_map := map[int]int{}
	for idx, lid in cfg.target_layer_ids {
		tap_map[lid] = idx
	}
	return DFlashDrafter{
		cfg:               cfg
		manifest:          manifest
		active:            true
		loaded:            true
		weight_ptrs:       map[string]voidptr{}
		pinned_ptrs:       map[string]voidptr{}
		target_layer_slot: tap_map
		confidence_thresh: 0.05
	}
}

fn (d &DFlashDrafter) lookup_weight(names []string) voidptr {
	for n in names {
		if p := d.weight_ptrs[n] {
			if p != unsafe { nil } {
				return p
			}
		}
		if p := d.pinned_ptrs[n] {
			if p != unsafe { nil } {
				return p
			}
		}
	}
	return unsafe { nil }
}

fn is_selector_codebook_tensor(name string) bool {
	return name.starts_with('candidate_selector.') && (name.contains('pred') || name.contains('succ') || name.contains('codebook'))
}
