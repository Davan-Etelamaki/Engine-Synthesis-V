module core

import crypto.sha256
import encoding.hex
import os
import x.json2

// Exl3LayerEntry describes one quantized linear layer shard in a per-layer
// EXL3 diffusion checkpoint manifest.
pub struct Exl3LayerEntry {
pub:
	name                  string
	file                  string
	sha256                string
	evaluated_sha256      string
	bits                  int
	in_features           int
	out_features          int
	mcg                   bool
	mul1                  bool
	bias                  bool
	calibration_rows      int
	proxy_error           f64
	source_weight_bytes   i64
	quantized_state_bytes i64
}

// Exl3RetainedEntry describes one retained high-precision (BF16/FP32) tensor
// shard in a per-layer EXL3 diffusion checkpoint manifest.
pub struct Exl3RetainedEntry {
pub:
	name   string
	file   string
	sha256 string
	dtype  string
}

// Exl3DiffusionManifest represents a parsed quantization.json manifest for a
// per-layer EXL3 diffusion checkpoint directory.
pub struct Exl3DiffusionManifest {
pub:
	dir                       string
	schema_version            int
	format                    string
	bits                      int
	effective_bpw             f64
	complete                  bool
	transformer_config_sha256 string
	unquantized_file          string
	unquantized_sha256        string
	unquantized_state_bytes   i64
	quantized_state_bytes     i64
	layers                    []Exl3LayerEntry
	retained                  []Exl3RetainedEntry
	config_path               string
}

fn validate_manifest_rel_path(rel string) ! {
	if rel.len == 0 {
		return error('empty manifest file path')
	}
	if rel.starts_with('/') || rel.starts_with('\\') || rel.contains('\\') {
		return error('unsafe manifest file path: ${rel}')
	}
	parts := rel.split('/')
	for p in parts {
		if p == '..' {
			return error('path traversal in manifest file path: ${rel}')
		}
	}
}

pub fn json_str(m map[string]json2.Any, keys []string) string {
	for k in keys {
		if v := m[k] {
			s := v.str()
			if s.len > 0 && s != 'null' {
				return s
			}
		}
	}
	return ''
}

pub fn json_bool(m map[string]json2.Any, keys []string, fallback bool) bool {
	for k in keys {
		if v := m[k] {
			match v {
				bool { return v }
				string {
					s := v.trim_space().to_lower()
					if s == 'true' || s == '1' {
						return true
					}
					if s == 'false' || s == '0' {
						return false
					}
				}
				i8, i16, int, i64, u8, u16, u32, u64 {
					return v.int() != 0
				}
				else {}
			}
		}
	}
	return fallback
}

pub fn json_int(m map[string]json2.Any, keys []string, fallback int) int {
	for k in keys {
		if v := m[k] {
			match v {
				i8, i16, int, i64, u8, u16, u32, u64, f32, f64 {
					return v.int()
				}
				string {
					s := v.trim_space()
					if s.len > 0 && s.is_int() {
						return s.int()
					}
				}
				else {}
			}
		}
	}
	return fallback
}

fn json_i64(m map[string]json2.Any, keys []string, fallback i64) i64 {
	for k in keys {
		if v := m[k] {
			match v {
				i8, i16, int, i64, u8, u16, u32, u64, f32, f64 {
					return v.i64()
				}
				string {
					s := v.trim_space()
					if s.len > 0 && s.is_int() {
						return s.i64()
					}
				}
				else {}
			}
		}
	}
	return fallback
}

pub fn json_f64(m map[string]json2.Any, keys []string, fallback f64) f64 {
	for k in keys {
		if v := m[k] {
			match v {
				i8, i16, int, i64, u8, u16, u32, u64, f32, f64 {
					return v.f64()
				}
				string {
					s := v.trim_space()
					if s.len > 0 {
						return s.f64()
					}
				}
				else {}
			}
		}
	}
	return fallback
}

fn parse_layer_entry(fallback_name string, entry json2.Any, default_bits int) !Exl3LayerEntry {
	m := entry.as_map()
	name := json_str(m, ['name', 'layer', 'module', 'key'])
	final_name := if name.len > 0 { name } else { fallback_name }
	file := json_str(m, ['file', 'path', 'shard', 'filename'])
	validate_manifest_rel_path(file)!
	digest := json_str(m, ['sha256', 'digest', 'hash']).to_lower()
	eval_digest := json_str(m, ['evaluated_sha256']).to_lower()
	bits := json_int(m, ['bits', 'bpw', 'quant_bits'], default_bits)
	mut in_features := json_int(m, ['in_features', 'in_dim', 'k'], 0)
	mut out_features := json_int(m, ['out_features', 'out_dim', 'n'], 0)
	if (in_features == 0 || out_features == 0) && 'shape' in m {
		shape_any := m['shape'] or { json2.Any([]json2.Any{}) }
		shape := shape_any.as_array()
		if shape.len >= 2 {
			if out_features == 0 {
				out_features = shape[0].int()
			}
			if in_features == 0 {
				in_features = shape[1].int()
			}
		}
	}
	return Exl3LayerEntry{
		name:                  final_name
		file:                  file
		sha256:                digest
		evaluated_sha256:      eval_digest
		bits:                  bits
		in_features:           in_features
		out_features:          out_features
		mcg:                   json_bool(m, ['mcg'], false)
		mul1:                  json_bool(m, ['mul1'], false)
		bias:                  json_bool(m, ['bias'], false)
		calibration_rows:      json_int(m, ['calibration_rows'], 0)
		proxy_error:           json_f64(m, ['proxy_error'], 0.0)
		source_weight_bytes:   json_i64(m, ['source_weight_bytes'], 0)
		quantized_state_bytes: json_i64(m, ['quantized_state_bytes'], 0)
	}
}

fn parse_retained_entry(fallback_name string, entry json2.Any) !Exl3RetainedEntry {
	m := entry.as_map()
	name := json_str(m, ['name', 'tensor', 'key'])
	final_name := if name.len > 0 { name } else { fallback_name }
	file := json_str(m, ['file', 'path', 'shard', 'filename'])
	validate_manifest_rel_path(file)!
	digest := json_str(m, ['sha256', 'digest', 'hash']).to_lower()
	dtype := json_str(m, ['dtype', 'precision', 'type'])
	return Exl3RetainedEntry{
		name:   final_name
		file:   file
		sha256: digest
		dtype:  dtype
	}
}

// parse_exl3_diffusion_manifest loads quantization.json from dir and parses
// both list and map schema layouts for quantized layers, retained tensors,
// unquantized.safetensors, and transformer_config.json metadata.
pub fn parse_exl3_diffusion_manifest(dir string) !Exl3DiffusionManifest {
	if dir.len == 0 || !os.is_dir(dir) {
		return error('exl3 manifest directory does not exist: ${dir}')
	}
	qpath := os.join_path(dir, 'quantization.json')
	if !os.is_file(qpath) {
		return error('missing quantization.json in ${dir}')
	}
	raw_txt := os.read_file(qpath)!
	root := json2.decode[json2.Any](raw_txt)!.as_map()
	schema_version := json_int(root, ['schema_version'], 0)
	format := json_str(root, ['format', 'quant_method', 'quant_type'])
	default_format := if format.len > 0 { format } else { 'exl3' }
	bits := json_int(root, ['bits', 'default_bits', 'quant_bits'], 0)
	effective_bpw := json_f64(root, ['effective_bits_per_source_element', 'effective_bpw', 'bpw', 'avg_bits'], f64(bits))
	complete := json_bool(root, ['complete'], false)
	tc_sha := json_str(root, ['transformer_config_sha256']).to_lower()
	unq_sha := json_str(root, ['unquantized_sha256']).to_lower()
	unq_explicit := json_str(root, ['unquantized_file'])
	unq_default := os.join_path(dir, 'unquantized.safetensors')
	unq_file := if unq_explicit.len > 0 {
		validate_manifest_rel_path(unq_explicit)!
		unq_explicit
	} else if unq_sha.len > 0 || os.is_file(unq_default) {
		'unquantized.safetensors'
	} else {
		''
	}
	unq_bytes := json_i64(root, ['unquantized_state_bytes'], 0)
	q_bytes := json_i64(root, ['quantized_state_bytes'], 0)

	mut layers := []Exl3LayerEntry{}
	for lkey in ['layers', 'quantized_layers', 'layer_shards'] {
		if lval := root[lkey] {
			match lval {
				[]json2.Any {
					for item in lval {
						layers << parse_layer_entry('', item, bits)!
					}
				}
				map[string]json2.Any {
					mut keys := lval.keys()
					keys.sort()
					for k in keys {
						layers << parse_layer_entry(k, lval[k] or { continue }, bits)!
					}
				}
				else {
					return error('invalid ${lkey} layout in ${qpath}')
				}
			}
			break
		}
	}

	mut retained := []Exl3RetainedEntry{}
	for rkey in ['retained', 'retained_tensors', 'fp_tensors', 'high_precision'] {
		if rval := root[rkey] {
			match rval {
				[]json2.Any {
					for item in rval {
						retained << parse_retained_entry('', item)!
					}
				}
				map[string]json2.Any {
					mut keys := rval.keys()
					keys.sort()
					for k in keys {
						retained << parse_retained_entry(k, rval[k] or { continue })!
					}
				}
				else {
					return error('invalid ${rkey} layout in ${qpath}')
				}
			}
			break
		}
	}

	tc_candidate := os.join_path(dir, 'transformer_config.json')
	cfg_candidate := os.join_path(dir, 'config.json')
	explicit_cfg := json_str(root, ['config_path', 'config'])
	config_path := if explicit_cfg.len > 0 {
		explicit_cfg
	} else if tc_sha.len > 0 || os.is_file(tc_candidate) {
		tc_candidate
	} else if os.is_file(cfg_candidate) {
		cfg_candidate
	} else {
		''
	}

	return Exl3DiffusionManifest{
		dir:                       dir
		schema_version:            schema_version
		format:                    default_format
		bits:                      bits
		effective_bpw:             effective_bpw
		complete:                  complete
		transformer_config_sha256: tc_sha
		unquantized_file:          unq_file
		unquantized_sha256:        unq_sha
		unquantized_state_bytes:   unq_bytes
		quantized_state_bytes:     q_bytes
		layers:                    layers
		retained:                  retained
		config_path:               config_path
	}
}

fn verify_single_manifest_file(dir string, label string, rel_file string, expected_sha string, verify_sha256 bool) ! {
	validate_manifest_rel_path(rel_file)!
	full_path := os.join_path(dir, rel_file)
	if !os.is_file(full_path) {
		return error('missing exl3 manifest file for ${label}: ${full_path}')
	}
	if !verify_sha256 {
		return
	}
	want := expected_sha.trim_space().to_lower()
	if want.len == 0 {
		return error('missing sha256 digest for ${label}: ${rel_file}')
	}
	if want.len != 64 {
		return error('invalid sha256 digest length (${want.len}) for ${label}: ${rel_file}')
	}
	data := os.read_bytes(full_path)!
	got := hex.encode(sha256.sum(data))
	if got != want {
		return error('sha256 mismatch for ${label} (${rel_file}): expected ${want}, got ${got}')
	}
}

// verify_exl3_manifest_files verifies that every layer shard, retained shard,
// optional unquantized.safetensors, and transformer_config.json referenced by m
// exists under m.dir, optionally checking SHA256 digests. Returns total verified files.
pub fn verify_exl3_manifest_files(m &Exl3DiffusionManifest, verify_sha256 bool) !int {
	if m.dir.len == 0 || !os.is_dir(m.dir) {
		return error('exl3 manifest directory does not exist: ${m.dir}')
	}
	mut checked := 0
	for layer in m.layers {
		verify_single_manifest_file(m.dir, layer.name, layer.file, layer.sha256, verify_sha256)!
		checked++
	}
	for ret in m.retained {
		verify_single_manifest_file(m.dir, ret.name, ret.file, ret.sha256, verify_sha256)!
		checked++
	}
	if m.unquantized_file.len > 0 {
		unq_path := os.join_path(m.dir, m.unquantized_file)
		if m.unquantized_sha256.len > 0 || os.is_file(unq_path) {
			verify_single_manifest_file(m.dir, 'unquantized', m.unquantized_file,
				m.unquantized_sha256, verify_sha256 && m.unquantized_sha256.len > 0)!
			checked++
		}
	}
	if m.transformer_config_sha256.len > 0 {
		verify_single_manifest_file(m.dir, 'transformer_config', 'transformer_config.json',
			m.transformer_config_sha256, verify_sha256)!
		checked++
	}
	return checked
}
