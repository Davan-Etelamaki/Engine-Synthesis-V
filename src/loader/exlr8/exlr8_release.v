module exlr8

// EXLR8 release folder discovery, hashes/ verification, expert index parsing
// (offsets, side vectors, error tables), expert checksum validation, and
// mapping to HF/engine tensor names + ModelManifest decoded entries.
// Fail-closed on unknown/corrupt/unsupported layouts and metadata.

import crypto.sha256
import json2
import loader.fitq
import loader.manifest
import math
import os

pub struct Exlr8DensePath {
pub:
	name     string // basename under dense/
	path     string
	override string // '' for base dense/, else the <OPTION> name
}

pub struct Exlr8Release {
pub:
	root               string
	dense_files        []Exlr8DensePath
	dense_override_dirs []string
	expert_index_files []string
	expert_trellis_files []string
	expert_store_files []string
	manifest_json      []string
	manifest_safetensors []string
	hash_files         []string
	index_slice_files  []string
}

pub struct Exlr8HashLine {
pub:
	sha256 string
	bytes  u64
}

fn exlr8_rel_list_dir(dir string) ![]string {
	entries := os.ls(dir) or { return error('EXLR8: cannot list ${dir}: ${err}') }
	mut out := entries.clone()
	out.sort()
	return out
}

fn exlr8_rel_join_rel(prefix string, name string) string {
	if prefix.len == 0 {
		return name
	}
	return '${prefix}/${name}'
}

const exlr8_rel_walk_max_depth = 16

fn exlr8_rel_walk_bounded(root string, real_root string, rel string, depth int) []string {
	mut out := []string{}
	if depth > exlr8_rel_walk_max_depth {
		return out
	}
	path := if rel.len == 0 { root } else { '${root}/${rel}' }
	prefix := if real_root.ends_with('/') { real_root } else { real_root + '/' }
	mut entries := os.ls(path) or { return out }
	entries.sort()
	for name in entries {
		full := '${path}/${name}'
		real_full := os.real_path(full)
		if real_full != real_root && !real_full.starts_with(prefix) {
			continue
		}
		r := exlr8_rel_join_rel(rel, name)
		if os.is_dir(full) {
			if os.is_link(full) {
				continue
			}
			out << exlr8_rel_walk_bounded(root, real_root, r, depth + 1)
		} else {
			out << r
		}
	}
	return out
}

pub fn exlr8_rel_walk(root string, rel string) []string {
	return exlr8_rel_walk_bounded(root, os.real_path(root), rel, 0)
}

// exlr8_dir_is_release detects an EXLR8 release folder from its layout
// (experts/ layer index files or dense/exlr8-dense-*.safetensors or
// manifests/exlr8-manifest-*).
pub fn exlr8_dir_is_release(root string) bool {
	if !os.is_dir(root) {
		return false
	}
	if os.is_dir('${root}/experts') {
		entries := os.ls('${root}/experts') or { []string{} }
		for e in entries {
			if e.starts_with('exlr8-layer-') && e.ends_with('.index.safetensors') {
				return true
			}
		}
	}
	if os.is_dir('${root}/dense') {
		entries := os.ls('${root}/dense') or { []string{} }
		for e in entries {
			if e.starts_with('exlr8-dense-') && e.ends_with('.safetensors') {
				return true
			}
		}
	}
	if os.is_dir('${root}/manifests') {
		entries := os.ls('${root}/manifests') or { []string{} }
		for e in entries {
			if e.starts_with('exlr8-manifest-') {
				return true
			}
		}
	}
	return false
}

fn exlr8_rel_validate_dense_name(name string) ! {
	if name.len == 0 || name.starts_with('.') || name.contains('/') || name.contains('\\')
		|| name.contains('..') {
		return error('EXLR8: unsafe dense file name ${name}')
	}
	if !name.ends_with('.safetensors') {
		return error('EXLR8: dense file ${name} is not a safetensors file')
	}
	valid := name.starts_with('exlr8-dense-') || name == 'exlr8-vocab.safetensors'
		|| name.starts_with('exlr8-extra-') || name.starts_with('exlr8-split-')
		|| name == 'exlr8-mtp.safetensors'
	if !valid {
		return error('EXLR8: unknown dense file name ${name}')
	}
}

fn exlr8_rel_scan_dense_dir(dir string, override string) ![]Exlr8DensePath {
	mut out := []Exlr8DensePath{}
	entries := exlr8_rel_list_dir(dir)!
	for name in entries {
		full := '${dir}/${name}'
		if os.is_dir(full) {
			return error('EXLR8: nested dense subdirectory not allowed: ${full}')
		}
		if !name.ends_with('.safetensors') {
			continue
		}
		exlr8_rel_validate_dense_name(name)!
		out << Exlr8DensePath{
			name:     name
			path:     full
			override: override
		}
	}
	return out
}

// exlr8_release_discover scans dense/, experts/, manifests/, hashes/ and
// index-slices/ and validates names/layout fail-closed.
pub fn exlr8_release_discover(root string) !Exlr8Release {
	if !os.is_dir(root) {
		return error('EXLR8: release root does not exist: ${root}')
	}
	mut dense_files := []Exlr8DensePath{}
	mut override_dirs := []string{}
	dense_dir := '${root}/dense'
	if os.is_dir(dense_dir) {
		entries := exlr8_rel_list_dir(dense_dir)!
		for name in entries {
			full := '${dense_dir}/${name}'
			if os.is_dir(full) {
				exlr8_check_dense_override_name(name)!
				files := exlr8_rel_list_dir(full)!
				mut has_st := false
				for fname in files {
					if os.is_dir('${full}/${fname}') {
						return error('EXLR8: nested dense override subdirectory not allowed: ${full}/${fname}')
					}
					if fname.ends_with('.safetensors') {
						has_st = true
					}
				}
				if !has_st {
					return error('EXLR8: dense override directory has no .safetensors files: ${full}')
				}
				override_dirs << name
				dense_files << exlr8_rel_scan_dense_dir(full, name)!
			} else if name.ends_with('.safetensors') {
				exlr8_rel_validate_dense_name(name)!
				dense_files << Exlr8DensePath{
					name:     name
					path:     full
					override: ''
				}
			}
		}
	} else {
		// Upstream accepts root-level dense/vocab files.
		entries := exlr8_rel_list_dir(root)!
		for name in entries {
			full := '${root}/${name}'
			if os.is_dir(full) {
				continue
			}
			if name.ends_with('.safetensors')
				&& (name.starts_with('exlr8-dense-') || name == 'exlr8-vocab.safetensors'
				|| name.starts_with('exlr8-extra-') || name.starts_with('exlr8-split-')) {
				exlr8_rel_validate_dense_name(name)!
				dense_files << Exlr8DensePath{
					name:     name
					path:     full
					override: ''
				}
			}
		}
	}
	if dense_files.len == 0 {
		return error('EXLR8: ${root}: no dense exlr8 safetensors files found')
	}
	dense_files.sort(a.name < b.name)
	override_dirs.sort()

	mut expert_index_files := []string{}
	mut expert_trellis_files := []string{}
	mut expert_store_files := []string{}
	experts_dir := '${root}/experts'
	if os.is_dir(experts_dir) {
		for name in exlr8_rel_list_dir(experts_dir)! {
			full := '${experts_dir}/${name}'
			if os.is_dir(full) {
				return error('EXLR8: unexpected subdirectory under experts/: ${name}')
			}
			if !name.ends_with('.safetensors') {
				continue
			}
			if !name.starts_with('exlr8-layer-') {
				return error('EXLR8: unknown expert file name ${name}')
			}
			rest := name['exlr8-layer-'.len..]
			dot := rest.index('.') or { return error('EXLR8: malformed expert file name ${name}') }
			layer_txt := rest[..dot]
			if layer_txt.len == 0 {
				return error('EXLR8: expert file ${name} has no layer id')
			}
			for i in 0 .. layer_txt.len {
				if layer_txt[i] < u8(`0`) || layer_txt[i] > u8(`9`) {
					return error('EXLR8: expert file ${name} has non-numeric layer id')
				}
			}
			suffix := rest[dot + 1..]
			if suffix == 'index.safetensors' {
				expert_index_files << full
			} else if suffix.ends_with('.safetensors') {
				token := suffix[..suffix.len - '.safetensors'.len]
				if token.len == 0 || token.contains('.') {
					return error('EXLR8: malformed expert store/width suffix in ${name}')
				}
				if exlr8_is_native_store(token) {
					expert_store_files << full
				} else {
					tok_k4 := exlr8_name_width(token) or {
						return error('EXLR8: unknown expert store/width ${token} in ${name}: ${err}')
					}
					if tok_k4 > 0 {
						expert_trellis_files << full
					} else {
						return error('EXLR8: unknown expert store/width ${token} in ${name}')
					}
				}
			}
		}
	}
	expert_index_files.sort()
	expert_trellis_files.sort()
	expert_store_files.sort()

	mut manifest_json := []string{}
	mut manifest_safetensors := []string{}
	manifests_dir := '${root}/manifests'
	if os.is_dir(manifests_dir) {
		mut seen_json := map[string]bool{}
		mut seen_st := map[string]bool{}
		for name in exlr8_rel_list_dir(manifests_dir)! {
			full := '${manifests_dir}/${name}'
			if os.is_dir(full) {
				return error('EXLR8: unexpected subdirectory under manifests/: ${name}')
			}
			if name.starts_with('exlr8-manifest-') && name.ends_with('.json') {
				variant := name['exlr8-manifest-'.len..name.len - '.json'.len]
				if variant.len == 0 {
					return error('EXLR8: manifest ${name} has empty name')
				}
				if variant in seen_st {
					return error('EXLR8: release ships both ${variant}.json and ${variant}.safetensors')
				}
				seen_json[variant] = true
				manifest_json << full
			} else if name.starts_with('exlr8-manifest-') && name.ends_with('.safetensors') {
				variant := name['exlr8-manifest-'.len..name.len - '.safetensors'.len]
				if variant.len == 0 {
					return error('EXLR8: manifest ${name} has empty name')
				}
				if variant in seen_json {
					return error('EXLR8: release ships both ${variant}.json and ${variant}.safetensors')
				}
				seen_st[variant] = true
				manifest_safetensors << full
			}
		}
	}
	manifest_json.sort()
	manifest_safetensors.sort()

	mut hash_files := []string{}
	hashes_dir := '${root}/hashes'
	if os.is_dir(hashes_dir) {
		hash_files = exlr8_rel_walk(hashes_dir, '')
		for h in hash_files {
			if !h.ends_with('.sha256') {
				return error('EXLR8: unexpected file under hashes/: ${h}')
			}
		}
		hash_files.sort()
	}

	mut index_slice_files := []string{}
	slices_dir := '${root}/index-slices'
	if os.is_dir(slices_dir) {
		index_slice_files = exlr8_rel_walk(slices_dir, '')
		index_slice_files.sort()
		for s in index_slice_files {
			if !s.ends_with('.safetensors') {
				return error('EXLR8: unexpected file under index-slices/: ${s}')
			}
			parts := s.split('/')
			if parts.len != 3 || !parts[0].starts_with('tp') || !parts[2].starts_with('rank') {
				return error('EXLR8: invalid index-slice path ${s}')
			}
			if !exlr8_is_native_store(parts[1]) {
				slice_k4 := exlr8_name_width(parts[1]) or {
					return error('EXLR8: invalid index-slice store ${parts[1]}: ${err}')
				}
				if slice_k4 <= 0 {
					return error('EXLR8: invalid index-slice store ${parts[1]}')
				}
			}
		}
	}
	return Exlr8Release{
		root:                 root
		dense_files:          dense_files
		dense_override_dirs:  override_dirs
		expert_index_files:   expert_index_files
		expert_trellis_files: expert_trellis_files
		expert_store_files:   expert_store_files
		manifest_json:        manifest_json
		manifest_safetensors: manifest_safetensors
		hash_files:           hash_files
		index_slice_files:    index_slice_files
	}
}

// exlr8_release_resolve_dense returns the resolved dense file paths after
// applying manifest dense override subdirectories in order (later wins).
fn exlr8_release_resolve_dense(rel &Exlr8Release, overrides []string) ![]string {
	// base files first
	mut resolved := map[string]string{}
	for f in rel.dense_files {
		if f.override == '' {
			resolved[f.name] = f.path
		}
	}
	for opt in overrides {
		mut found := false
		for d in rel.dense_override_dirs {
			if d == opt {
				found = true
			}
		}
		if !found {
			return error('EXLR8: dense override directory not found: dense/${opt}')
		}
		for f in rel.dense_files {
			if f.override == opt {
				resolved[f.name] = f.path
			}
		}
	}
	mut names := []string{cap: resolved.len}
	for n, _ in resolved {
		names << n
	}
	names.sort()
	mut out := []string{cap: names.len}
	for n in names {
		out << (resolved[n] or { '' })
	}
	return out
}

// exlr8_release_hash_parse parses a "<sha256> <bytes>" hash sidecar line.
pub fn exlr8_release_hash_parse(text string, ctx string) !Exlr8HashLine {
	trimmed := text.trim_space()
	if trimmed.len == 0 {
		return error('EXLR8 ${ctx}: hash file is empty')
	}
	if trimmed.contains('\n') {
		// allow trailing newline only
		lines := trimmed.split('\n')
		if lines.len != 1 {
			return error('EXLR8 ${ctx}: hash file must hold exactly one line')
		}
	}
	parts := trimmed.fields()
	if parts.len != 2 {
		return error('EXLR8 ${ctx}: expected "<sha256> <bytes>", got ${trimmed}')
	}
	hex := parts[0]
	if hex.len != 64 {
		return error('EXLR8 ${ctx}: sha256 must be 64 hex digits')
	}
	for i in 0 .. hex.len {
		c := hex[i]
		ok := (c >= u8(`0`) && c <= u8(`9`)) || (c >= u8(`a`) && c <= u8(`f`))
			|| (c >= u8(`A`) && c <= u8(`F`))
		if !ok {
			return error('EXLR8 ${ctx}: sha256 has non-hex character')
		}
	}
	bytes_txt := parts[1]
	for i in 0 .. bytes_txt.len {
		if bytes_txt[i] < u8(`0`) || bytes_txt[i] > u8(`9`) {
			return error('EXLR8 ${ctx}: byte count ${bytes_txt} is not an integer')
		}
	}
	bytes := bytes_txt.u64()
	if bytes.str() != bytes_txt {
		return error('EXLR8 ${ctx}: byte count ${bytes_txt} is out of range')
	}
	return Exlr8HashLine{
		sha256: hex.to_lower()
		bytes:  bytes
	}
}

// exlr8_release_hash_sidecar relpath maps a release-relative file path to its
// hashes/ sidecar path. Expert files are stored without the experts/ prefix.
pub fn exlr8_release_hash_sidecar(relpath string) string {
	if relpath.starts_with('experts/') {
		return 'hashes/${relpath[8..]}.sha256'
	}
	return 'hashes/${relpath}.sha256'
}

// exlr8_release_verify_hash verifies one release file against its hashes/
// sidecar ("<sha256> <bytes>").
pub fn exlr8_release_verify_hash(root string, relpath string) ! {
	target := '${root}/${relpath}'
	if !os.is_file(target) {
		return error('EXLR8: file not found for hash verification: ${target}')
	}
	sidecar_rel := exlr8_release_hash_sidecar(relpath)
	sidecar := '${root}/${sidecar_rel}'
	if !os.is_file(sidecar) {
		return error('EXLR8: hash sidecar not found: ${sidecar}')
	}
	text := os.read_file(sidecar) or { return error('EXLR8: cannot read hash sidecar ${sidecar}') }
	line := exlr8_release_hash_parse(text, sidecar)!
	actual_size := os.file_size(target)
	if actual_size != line.bytes {
		return error('EXLR8: hash byte size mismatch for ${relpath}: ${actual_size} != ${line.bytes}')
	}
	// Streaming SHA-256 over the file.
	mut d := sha256.new()
	mut f := os.open(target)!
	defer {
		f.close()
	}
	chunk := 4 * 1024 * 1024
	mut pos := u64(0)
	for pos < actual_size {
		take := if actual_size - pos > u64(chunk) { u64(chunk) } else { actual_size - pos }
		raw := f.read_bytes_at(int(take), pos)
		if u64(raw.len) != take {
			return error('EXLR8: short read hashing ${target}')
		}
		d.write(raw)!
		pos += take
	}
	got := d.sum([]u8{}).hex()
	if got != line.sha256 {
		return error('EXLR8: sha256 mismatch for ${relpath}: ${got} != ${line.sha256}')
	}
}

// ---- Expert index ----

pub struct Exlr8ExpertBlock {
pub mut:
	prefix         string // '' routed or 'shared.'
	token          string // width/store token
	is_store       bool
	entries        int // E' (E or 1)
	index          []i64 // E'*3*U*2
	checksums      []u64 // E'*3*U
	gate_su_block  []f32
	up_su_block    []f32
	down_sv_block  []f32
	gate_svh       []f32
	up_svh         []f32
	down_suh       []f32
	err_gate       []f32
	err_up         []f32
	err_down       []f32
	heldout_tokens []i32
}

pub struct Exlr8ExpertIndex {
pub:
	path                string
	header              manifest.SafetensorsFile
	format_version      string
	layer               int
	hidden_size         int
	intermediate_size   int
	n_routed_experts    int
	units               int
	first_moe_layer     int
	num_hidden_layers   int
	tensor_prefix       string
	hf_prefix           string
	expert_names        map[string]string
	widths              []string // routed trellis kK tokens
	shared_widths       []string
	stores              []string
	shared_stores       []string
	trellis_files       []string
	store_files         []string
	codebook_meta       string
	rotation            string
	sign_seed           string
	sharding            string
	checksum_mode       string
	hessian             string
	hessian_rule        string
	shrink              string
	error_reference     string
	error_inputs        string
	max_heldout         int
	min_heldout         int
	encoder_commit      string
	writer_commit       string
	exllamav3_version   string
	signs_in            []i8
	signs_out           []i8
	blocks              map[string]Exlr8ExpertBlock
pub mut:
	qheal               map[string][]u8
}

pub fn exlr8_meta_int(m map[string]string, key string, default_v int) !int {
	if key !in m {
		return default_v
	}
	s := m[key].trim_space()
	if s.len == 0 {
		return error('EXLR8: metadata ${key} is empty')
	}
	mut start := 0
	if s[0] == u8(`-`) {
		return error('EXLR8: metadata ${key} must be non-negative: ${s}')
	}
	if start >= s.len {
		return error('EXLR8: metadata ${key} is not an integer: ${s}')
	}
	mut v := i64(0)
	for i in start .. s.len {
		c := s[i]
		if c < u8(`0`) || c > u8(`9`) {
			return error('EXLR8: metadata ${key} is not an integer: ${s}')
		}
		d := i64(c - u8(`0`))
		if v > (i64(0x7fffffff) - d) / 10 {
			return error('EXLR8: metadata ${key} exceeds INT_MAX: ${s}')
		}
		v = v * 10 + d
	}
	return int(v)
}

fn exlr8_meta_int_or(m map[string]string, key string, default_v int) int {
	return exlr8_meta_int(m, key, default_v) or { default_v }
}

fn exlr8_meta_list(text string) []string {
	mut out := []string{}
	for part in text.split(',') {
		t := part.trim_space()
		if t.len > 0 {
			out << t
		}
	}
	return out
}

fn exlr8_parse_width_tokens(text string, ctx string) ![]string {
	_ = ctx
	if text.trim_space().len == 0 {
		return []string{}
	}
	widths := exlr8_parse_width_list(text)!
	mut out := []string{cap: widths.len}
	for k4 in widths {
		out << exlr8_width_name(k4)
	}
	return out
}

fn exlr8_expert_names_parse(text string) !map[string]string {
	if text.trim_space().len == 0 {
		return map[string]string{}
	}
	raw := json2.decode[json2.Any](text) or {
		return error('EXLR8: expert_names metadata is not valid JSON: ${err}')
	}
	obj := match raw {
		map[string]json2.Any { raw as map[string]json2.Any }
		else { return error('EXLR8: expert_names metadata must be a JSON object') }
	}
	mut out := map[string]string{}
	for k, v in obj {
		s := match v {
			string { v as string }
			else { return error('EXLR8: expert_names[${k}] must be a string') }
		}
		out[k] = s
	}
	for req in ['gate', 'up', 'down', 'shared.gate', 'shared.up', 'shared.down'] {
		if req !in out {
			return error('EXLR8: expert_names metadata missing ${req}')
		}
	}
	return out
}

// exlr8_expert_checksum_xxh64 computes the expert unit checksum over raw
// trellis/native bytes, 128 fp16 channel values, projection block scales and
// optional trailing bytes (mixed codebook id).
pub fn exlr8_expert_checksum_xxh64(raw []u8, channels []f32, block []f32, extra []u8) u64 {
	mut h := exlr8_xxh64_new()
	h.update(raw)
	for cv in channels {
		bits := fitq.fitq_f32_to_f16_bits(cv)
		h.update([u8(bits & 0xff), u8(bits >> 8)])
	}
	for bv in block {
		bits := fitq.fitq_f32_to_f16_bits(bv)
		h.update([u8(bits & 0xff), u8(bits >> 8)])
	}
	if extra.len > 0 {
		h.update(extra)
	}
	return h.digest()
}

// exlr8_expert_checksum_verify compares a computed checksum against expected.
pub fn exlr8_expert_checksum_verify(raw []u8, channels []f32, block []f32, extra []u8, expected u64) ! {
	got := exlr8_expert_checksum_xxh64(raw, channels, block, extra)
	if got != expected {
		return error('EXLR8 expert checksum mismatch: ${got:x} != ${expected:x}')
	}
}

fn exlr8_fill_f32_tensor(header &manifest.SafetensorsFile, name string) ![]f32 {
	return exlr8_read_f16_vec(header, name)
}

fn exlr8_fill_f32_f32(header &manifest.SafetensorsFile, name string) ![]f32 {
	return exlr8_read_f32_vec(header, name)
}

// exlr8_expert_index_load parses and validates an
// experts/exlr8-layer-LLL.index.safetensors file.
pub fn exlr8_expert_index_load(path string) !Exlr8ExpertIndex {
	header := manifest.open_safetensors_header(path)!
	format_version := exlr8_format_from_metadata(header.metadata)!
	mut scheme := ''
	if format_version == exlr8_format_v4 {
		scheme = exlr8_scheme_from_metadata(header.metadata)!
	}
	_ = scheme
	meta := header.metadata
	layer := exlr8_meta_int(meta, 'layer', -1)!
	if layer < 0 {
		if 'layer' !in meta {
			return error('EXLR8 ${path}: index metadata missing layer')
		}
		return error('EXLR8 ${path}: invalid layer metadata')
	}
	if 'hidden_size' !in meta {
		return error('EXLR8 ${path}: index metadata missing hidden_size')
	}
	if 'moe_intermediate_size' !in meta {
		return error('EXLR8 ${path}: index metadata missing moe_intermediate_size')
	}
	if 'n_routed_experts' !in meta {
		return error('EXLR8 ${path}: index metadata missing n_routed_experts')
	}
	h := exlr8_meta_int(meta, 'hidden_size', 0)!
	i_dim := exlr8_meta_int(meta, 'moe_intermediate_size', 0)!
	e_count := exlr8_meta_int(meta, 'n_routed_experts', 0)!
	meta_model := meta['model'] or { 'GlmMoeDsaForCausalLM' }
	_ = meta_model
	if h <= 0 || h % 128 != 0 {
		return error('EXLR8 ${path}: hidden_size ${h} must be a positive multiple of 128')
	}
	if i_dim <= 0 || i_dim % 128 != 0 {
		return error('EXLR8 ${path}: moe_intermediate_size ${i_dim} must be a positive multiple of 128')
	}
	if e_count <= 0 {
		return error('EXLR8 ${path}: n_routed_experts ${e_count} must be positive')
	}
	u := i_dim / 128
	widths := exlr8_parse_width_tokens(meta['widths'] or { '' }, '${path}: widths')!
	shared_widths := exlr8_parse_width_tokens(meta['shared_widths'] or { '' }, '${path}: shared_widths')!
	stores := exlr8_meta_list(meta['stores'] or { '' })
	shared_stores := exlr8_meta_list(meta['shared_stores'] or { '' })
	for st in stores {
		if !exlr8_is_native_store(st) {
			return error('EXLR8 ${path}: unsupported store ${st}')
		}
	}
	for st in shared_stores {
		if !exlr8_is_native_store(st) {
			return error('EXLR8 ${path}: unsupported shared store ${st}')
		}
	}
	if widths.len == 0 && stores.len == 0 {
		return error('EXLR8 ${path}: index metadata lists no widths or stores')
	}
	if shared_widths.len == 0 && shared_stores.len == 0 {
		return error('EXLR8 ${path}: index metadata lists no shared widths or stores')
	}
	trellis_files := exlr8_meta_list(meta['trellis_files'] or { '' })
	store_files := exlr8_meta_list(meta['store_files'] or { '' })
	expert_names := if 'expert_names' in meta {
		exlr8_expert_names_parse(meta['expert_names'])!
	} else {
		mut defn := map[string]string{}
		for pp in ['gate', 'up', 'down'] {
			defn[pp] = 'mlp.experts.{e}.${pp}_proj'
			defn['shared.${pp}'] = 'mlp.shared_experts.${pp}_proj'
		}
		defn
	}
	mut signs_in := []i8{}
	mut signs_out := []i8{}
	if widths.len > 0 {
		if 'signs.in' !in header.tensors || 'signs.out' !in header.tensors {
			return error('EXLR8 ${path}: trellis layer missing signs.in/signs.out')
		}
		for sn in ['signs.in', 'signs.out'] {
			exlr8_dense_require_tensor(&header, sn, 'I8', [i64(h)])!
		}
		signs_in = exlr8_read_i8_vec(&header, 'signs.in')!
		signs_out = exlr8_read_i8_vec(&header, 'signs.out')!
		for s in signs_in {
			if s != 1 && s != -1 {
				return error('EXLR8 ${path}: signs.in contains ${s}, expected +/-1')
			}
		}
		for s in signs_out {
			if s != 1 && s != -1 {
				return error('EXLR8 ${path}: signs.out contains ${s}, expected +/-1')
			}
		}
	}
	mut blocks := map[string]Exlr8ExpertBlock{}
	// Routed block(s)
	for tk in widths {
		b := exlr8_expert_load_block(&header, '', tk, false, e_count, u, h, i_dim, path)!
		blocks[tk] = b
	}
	for st in stores {
		b := exlr8_expert_load_block(&header, '', st, true, e_count, u, h, i_dim, path)!
		blocks[st] = b
	}
	for tk in shared_widths {
		b := exlr8_expert_load_block(&header, 'shared.', tk, false, 1, u, h, i_dim, path)!
		blocks['shared.${tk}'] = b
	}
	for st in shared_stores {
		b := exlr8_expert_load_block(&header, 'shared.', st, true, 1, u, h, i_dim, path)!
		blocks['shared.${st}'] = b
	}
	return Exlr8ExpertIndex{
		path:              path
		header:            header
		format_version:    format_version
		layer:             layer
		hidden_size:       h
		intermediate_size: i_dim
		n_routed_experts:  e_count
		units:             u
		first_moe_layer:   exlr8_meta_int_or(meta, 'first_moe_layer', 3)
		num_hidden_layers: exlr8_meta_int_or(meta, 'num_hidden_layers', 78)
		tensor_prefix:     meta['tensor_prefix'] or { 'model.layers.' }
		hf_prefix:         meta['hf_prefix'] or { '' }
		expert_names:      expert_names
		widths:            widths
		shared_widths:     shared_widths
		stores:            stores
		shared_stores:     shared_stores
		trellis_files:     trellis_files
		store_files:       store_files
		codebook_meta:     meta['codebook'] or { '' }
		rotation:          meta['rotation'] or { '' }
		sign_seed:         meta['sign_seed'] or { '' }
		sharding:          meta['sharding'] or { '' }
		checksum_mode:     meta['checksum'] or { '' }
		hessian:           meta['hessian'] or { '' }
		hessian_rule:      meta['hessian_rule'] or { '' }
		shrink:            meta['shrink'] or { '' }
		error_reference:   meta['error_reference'] or { '' }
		error_inputs:      meta['error_inputs'] or { '' }
		max_heldout:       exlr8_meta_int_or(meta, 'max_heldout', 0)
		min_heldout:       exlr8_meta_int_or(meta, 'min_heldout', 0)
		encoder_commit:    meta['encoder_commit'] or { '' }
		writer_commit:     meta['writer_commit'] or { '' }
		exllamav3_version: meta['exllamav3_version'] or { '' }
		signs_in:          signs_in
		signs_out:         signs_out
		blocks:            blocks
	}
}

fn exlr8_expert_load_block(header &manifest.SafetensorsFile, prefix string, token string, is_store bool, e_prime int, u int, h int, i_dim int, path string) !Exlr8ExpertBlock {
	p := '${prefix}${token}'
	index_name := '${p}.index'
	checksum_name := '${p}.checksum'
	exlr8_dense_require_tensor(header, index_name, 'I64', [i64(e_prime), 3, i64(u), 2])!
	exlr8_dense_require_tensor(header, checksum_name, 'U64', [i64(e_prime), 3, i64(u)])!
	index := exlr8_read_i64_vec(header, index_name)!
	checksums := exlr8_read_u64_vec(header, checksum_name)!
	if index.len != e_prime * 3 * u * 2 {
		return error('EXLR8 ${path}: ${index_name} element count mismatch')
	}
	if checksums.len != e_prime * 3 * u {
		return error('EXLR8 ${path}: ${checksum_name} element count mismatch')
	}
	mut unit_bytes := i64(0)
	if is_store {
		if token == 'mxfp4' {
			if i64(h) > i64(0x7fffffff) / 68 {
				return error('EXLR8 ${path}: hidden_size ${h} overflows mxfp4 unit bytes')
			}
			unit_bytes = i64(h) * 68
		} else if token == 'fp8b32' {
			if i64(h) > (i64(0x7fffffff) - i64(h) / 8) / 128 {
				return error('EXLR8 ${path}: hidden_size ${h} overflows fp8b32 unit bytes')
			}
			unit_bytes = i64(h) * 128 + i64(h) / 8
		} else {
			return error('EXLR8 ${path}: unsupported native store ${token}')
		}
	} else {
		k4 := exlr8_name_width(token)!
		tb := i64(exlr8_tile_bytes(k4))
		if i64(h) > (i64(0x7fffffff) * 2) / tb {
			return error('EXLR8 ${path}: hidden_size ${h} overflows trellis unit bytes')
		}
		unit_bytes = i64(h) * tb / 2
	}
	if unit_bytes <= 0 || unit_bytes > i64(0x7fffffff) {
		return error('EXLR8 ${path}: unit bytes ${unit_bytes} out of range for ${token}')
	}
	// Validate every unit offset/length pair.
	for i in 0 .. index.len / 2 {
		off := index[i * 2]
		len := index[i * 2 + 1]
		if off < 0 {
			return error('EXLR8 ${path}: ${index_name} has negative offset ${off}')
		}
		if len != unit_bytes {
			return error('EXLR8 ${path}: ${index_name} unit length ${len} != B ${unit_bytes}')
		}
	}
	mut b := Exlr8ExpertBlock{
		prefix:    prefix
		token:     token
		is_store:  is_store
		entries:   e_prime
		index:     index
		checksums: checksums
	}
	if !is_store {
		blocks_count := h / 128
		gate_su := '${p}.gate.su_block'
		up_su := '${p}.up.su_block'
		down_sv := '${p}.down.sv_block'
		gate_svh := '${p}.gate.svh'
		up_svh := '${p}.up.svh'
		down_suh := '${p}.down.suh'
		exlr8_dense_require_tensor(header, gate_su, 'F16', [i64(e_prime), i64(blocks_count)])!
		exlr8_dense_require_tensor(header, up_su, 'F16', [i64(e_prime), i64(blocks_count)])!
		exlr8_dense_require_tensor(header, down_sv, 'F16', [i64(e_prime), i64(blocks_count)])!
		exlr8_dense_require_tensor(header, gate_svh, 'F16', [i64(e_prime), i64(i_dim)])!
		exlr8_dense_require_tensor(header, up_svh, 'F16', [i64(e_prime), i64(i_dim)])!
		exlr8_dense_require_tensor(header, down_suh, 'F16', [i64(e_prime), i64(i_dim)])!
		b.gate_su_block = exlr8_fill_f32_tensor(header, gate_su)!
		b.up_su_block = exlr8_fill_f32_tensor(header, up_su)!
		b.down_sv_block = exlr8_fill_f32_tensor(header, down_sv)!
		b.gate_svh = exlr8_fill_f32_tensor(header, gate_svh)!
		b.up_svh = exlr8_fill_f32_tensor(header, up_svh)!
		b.down_suh = exlr8_fill_f32_tensor(header, down_suh)!
		// Optional error tables and heldout counts.
		err_gate := '${p}.err_gate'
		err_up := '${p}.err_up'
		err_down := '${p}.err_down'
		held := '${prefix}heldout_tokens'
		if err_gate in header.tensors {
			exlr8_dense_require_tensor(header, err_gate, 'F32', [i64(e_prime), i64(u)])!
			b.err_gate = exlr8_fill_f32_f32(header, err_gate)!
		}
		if err_up in header.tensors {
			exlr8_dense_require_tensor(header, err_up, 'F32', [i64(e_prime), i64(u)])!
			b.err_up = exlr8_fill_f32_f32(header, err_up)!
		}
		if err_down in header.tensors {
			exlr8_dense_require_tensor(header, err_down, 'F32', [i64(e_prime)])!
			b.err_down = exlr8_fill_f32_f32(header, err_down)!
		}
		if held in header.tensors {
			exlr8_dense_require_tensor(header, held, 'I32', [i64(e_prime)])!
			raw := exlr8_read_tensor_bytes(header, held)!
			mut hv := []i32{cap: e_prime}
			for i in 0 .. e_prime {
				bits := u32(raw[i * 4]) | (u32(raw[i * 4 + 1]) << 8) | (u32(raw[i * 4 + 2]) << 16)
					| (u32(raw[i * 4 + 3]) << 24)
				hv << i32(bits)
			}
			b.heldout_tokens = hv
		}
	}
	exlr8_validate_expert_block_stats(&b, path, u)!
	return b
}

fn exlr8_validate_f32_nonneg_table(vals []f32, expected int, name string, path string) ! {
	if vals.len == 0 {
		return
	}
	if vals.len != expected {
		return error('EXLR8 ${path}: ${name} len ${vals.len} != expected ${expected}')
	}
	for i, v in vals {
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) || v < f32(0.0) {
			return error('EXLR8 ${path}: ${name}[${i}] must be finite and >= 0 (got ${v})')
		}
	}
}

fn exlr8_validate_expert_block_stats(b &Exlr8ExpertBlock, path string, n_units int) ! {
	exlr8_validate_f32_nonneg_table(b.err_gate, b.entries * n_units, 'err_gate', path)!
	exlr8_validate_f32_nonneg_table(b.err_up, b.entries * n_units, 'err_up', path)!
	exlr8_validate_f32_nonneg_table(b.err_down, b.entries, 'err_down', path)!
	if b.heldout_tokens.len > 0 {
		if b.heldout_tokens.len != b.entries {
			return error('EXLR8 ${path}: heldout_tokens len ${b.heldout_tokens.len} != expected ${b.entries}')
		}
		for i, cnt in b.heldout_tokens {
			if cnt < 0 {
				return error('EXLR8 ${path}: heldout_tokens[${i}] must be >= 0 (got ${cnt})')
			}
		}
	}
}

// exlr8_expert_index_unit_offset returns (offset, length) for expert e (or
// shared when e<0), projection 0=gate/1=up/2=down, unit h.
pub fn exlr8_expert_block_entry(b &Exlr8ExpertBlock, e int, proj int, unit int) !( i64, i64 ) {
	j := if e < 0 { 0 } else { e }
	n_units := if b.entries > 0 { b.checksums.len / (b.entries * 3) } else { 0 }
	if j < 0 || j >= b.entries || proj < 0 || proj > 2 || unit < 0 || unit >= n_units {
		return error('EXLR8: expert block ${b.prefix}${b.token} entry out of range')
	}
	k := (((j * 3) + proj) * n_units + unit) * 2
	return b.index[k], b.index[k + 1]
}

// exlr8_expert_block_checksum returns the stored checksum for one unit.
pub fn exlr8_expert_block_checksum(b &Exlr8ExpertBlock, e int, proj int, unit int) !u64 {
	j := if e < 0 { 0 } else { e }
	n_units := if b.entries > 0 { b.checksums.len / (b.entries * 3) } else { 0 }
	if j < 0 || j >= b.entries || proj < 0 || proj > 2 || unit < 0 || unit >= n_units {
		return error('EXLR8: expert block ${b.prefix}${b.token} checksum entry out of range')
	}
	return b.checksums[((j * 3) + proj) * n_units + unit]
}

// exlr8_expert_offset_in_file maps a unit offset/length to a trellis/store
// data tensor and validates it lies inside the tensor's byte range.
pub fn exlr8_expert_validate_unit_bounds(header &manifest.SafetensorsFile, tensor_name string, off i64, len i64) ! {
	if tensor_name !in header.tensors {
		return error('EXLR8 ${header.path}: expert data tensor ${tensor_name} absent')
	}
	meta := header.tensors[tensor_name]
	if meta.offset > ~u64(0) - header.data_offset || meta.length > ~u64(0) - (header.data_offset + meta.offset) {
		return error('EXLR8 ${header.path}: tensor ${tensor_name} data range overflows u64')
	}
	data_start := header.data_offset + meta.offset
	data_end := data_start + meta.length
	uoff := u64(off)
	ulen := u64(len)
	if off < 0 || len < 0 || uoff < data_start || uoff > data_end || ulen > data_end - uoff {
		return error('EXLR8 ${header.path}: unit offset ${off}+${len} outside ${tensor_name}')
	}
}

// exlr8_manifest_default_name returns the single manifest variant shipped in
// a release (refuses zero or multiple variants).
fn exlr8_manifest_default_name(root string) !string {
	mut names := map[string]bool{}
	for base in [os.join_path(root, 'manifests'), root] {
		if !os.is_dir(base) {
			continue
		}
		entries := os.ls(base) or {
			eprintln('[loader] WARN: exlr8_manifest_default_name ls ${base}: ${err}')
			continue
		}
		for e in entries {
			if e.starts_with('exlr8-manifest-') {
				if e.ends_with('.json') {
					names[e['exlr8-manifest-'.len..e.len - '.json'.len]] = true
				} else if e.ends_with('.safetensors') {
					names[e['exlr8-manifest-'.len..e.len - '.safetensors'.len]] = true
				}
			}
		}
	}
	if names.len == 0 {
		return error('EXLR8: no manifests/exlr8-manifest-* found under ${root}')
	}
	if names.len > 1 {
		return error('EXLR8: multiple manifest variants under ${root}; pick one explicitly')
	}
	for n, _ in names {
		return n
	}
	return error('EXLR8: no manifest variant')
}

// exlr8_release_plan_token_check verifies one manifest width/store token
// against the layer index's stored widths/stores.
fn exlr8_release_plan_token_check(tok string, valid []string, ctx string) ! {
	if tok !in valid {
		return error('EXLR8 manifest ${ctx}: token ${tok} is not stored by the layer')
	}
	if exlr8_is_native_store(tok) {
		return
	}
	k4 := exlr8_name_width(tok) or {
		return error('EXLR8 manifest ${ctx}: invalid width token ${tok}')
	}
	if exlr8_width_name(k4) != tok {
		return error('EXLR8 manifest ${ctx}: non-canonical width token ${tok}')
	}
}

// exlr8_build_model_manifest maps an EXLR8 release to a ModelManifest with
// decoded-f16/f32 tensor entries under HF/engine tensor names.
// exlr8_reject_unsupported_tp_slices refuses to serve a release whose TP
// index slices would need rank substitution. The runtime decoder always reads
// the full base index files, so accepting such a release would silently serve
// base weights instead of the selected slice.
fn exlr8_reject_unsupported_tp_slices(root string, rel &Exlr8Release, m &Exlr8Manifest) ! {
	if rel.index_slice_files.len > 0 {
		return error('EXLR8 TP index slices unsupported: release ${root} carries ${rel.index_slice_files.len} index-slice file(s); refusing to serve base weights without applying slice substitution')
	}
	if m.bundled_slices {
		return error('EXLR8 TP index slices unsupported: manifest ${m.path} carries bundled slices; refusing to serve base weights without applying slice substitution')
	}
}

// exlr8_reject_vision_tensors refuses EXLR8 releases carrying vision weights:
// the runtime model manifest exposes no vision shards and the EXLR8 decoder
// only serves dense/vocab/extra/experts text weights.
pub fn exlr8_reject_vision_tensors(tensors map[string]manifest.TensorMeta) ! {
	for name, _ in tensors {
		tl := name.to_lower()
		if tl.starts_with('visual.') || tl.starts_with('vision_tower.')
			|| tl.starts_with('model.visual.') || tl.starts_with('mm_projector.')
			|| tl.starts_with('vision_encoder.') || tl.starts_with('patch_merger.')
			|| tl.starts_with('vision_language_adapter.') || tl.starts_with('pre_mm_projector_norm.') {
			return error('EXLR8 vision tensors are unsupported: release carries vision tensor ${name}; refusing to serve without vision weights')
		}
	}
}

pub fn exlr8_build_model_manifest(root string, manifest_name string) !manifest.ModelManifest {
	cfg := manifest.load_model_config(root)!
	rel := exlr8_release_discover(root)!
	mname := if manifest_name.len > 0 { manifest_name } else { exlr8_manifest_default_name(root)! }
	exlr8_m := exlr8_manifest_load(root, mname)!
	exlr8_reject_unsupported_tp_slices(root, &rel, &exlr8_m)!
	if cfg.has_vision_encoder {
		return error('EXLR8 vision tensors/config are unsupported: config declares vision_encoder in ${root}; refusing to serve without vision weights')
	}
	mut tensors := map[string]manifest.TensorMeta{}
	mut shard_paths := []string{}
	// Resolve dense files through manifest overrides.
	overrides := exlr8_m.dense_overrides.clone()
	resolved_dense := exlr8_release_resolve_dense(&rel, overrides)!
	for p in resolved_dense {
		df := exlr8_dense_file_load(p)!
		shard_paths << p
		mut widths := map[string]string{}
		if df.has_layer && (df.contents == 'dense' || df.contents == '') && (df.group == '' || df.group == 'layers') {
			widths = exlr8_manifest_dense_widths(&exlr8_m, df.layer)
		}
		selected := exlr8_dense_select(&df, widths)!
		mut pre := ''
		if df.contents == 'vocab' || os.file_name(p) == 'exlr8-vocab.safetensors' {
			pre = '' // vocab uses vector/matrix map below
		} else if df.hf_prefix.len > 0 {
			pre = df.hf_prefix
		} else if df.tensor_prefix.len > 0 && df.has_layer {
			pre = '${df.tensor_prefix}${df.layer}.'
		} else if df.has_layer && (df.group == '' || df.group == 'layers') {
			pre = 'model.layers.${df.layer}.'
		}
		is_vocab := df.contents == 'vocab' || os.file_name(p) == 'exlr8-vocab.safetensors'
		mut vocab_names := map[string]string{}
		if is_vocab {
			if 'hf_names' in df.header.metadata {
				raw := json2.decode[json2.Any](df.header.metadata['hf_names']) or {
					return error('EXLR8 ${p}: hf_names is not valid JSON')
				}
				obj := match raw {
					map[string]json2.Any { raw as map[string]json2.Any }
					else { return error('EXLR8 ${p}: hf_names must be an object') }
				}
				for k, v in obj {
					vocab_names[k] = match v {
						string { v as string }
						else { return error('EXLR8 ${p}: hf_names[${k}] must be a string') }
					}
				}
			} else {
				vocab_names['embed_tokens'] = 'model.embed_tokens'
				vocab_names['lm_head'] = 'lm_head'
				vocab_names['norm.weight'] = 'model.norm.weight'
			}
		}
		for stored, mtx in selected {
			mn := if is_vocab { vocab_names[stored] or { stored } } else { '${pre}${stored}' }
			shape := [mtx.record[1], mtx.record[2]]
			elems := u64(shape[0]) * u64(shape[1])
			if elems > u64(0x7fffffff) / 2 {
				return error('EXLR8 ${p}: matrix ${mn} decoded f16 exceeds 2 GiB cap')
			}
			if mn in tensors {
				return error('EXLR8: duplicate tensor ${mn}')
			}
			tensors[mn] = manifest.TensorMeta{
				name:   mn
				dtype:  manifest.exlr8_decoded_f16
				shape:  shape
				offset: u64(0)
				length: elems * 2
			}
		}
		for vn in df.vectors {
			meta := df.header.tensors[vn] or { return error('EXLR8 ${p}: vector ${vn} absent') }
			mn := if is_vocab { vocab_names[vn] or { vn } } else if pre.len > 0 { '${pre}${vn}' } else { vn }
			if mn in tensors {
				return error('EXLR8: duplicate tensor ${mn}')
			}
			elems := exlr8_dense_tensor_elems(meta)!
			is_f32 := meta.dtype == 'F32'
			dt := if is_f32 { manifest.exlr8_decoded_f32 } else { manifest.exlr8_decoded_f16 }
			stride := if is_f32 { u64(4) } else { u64(2) }
			if elems > u64(0x7fffffff) / stride {
				return error('EXLR8 ${p}: vector ${mn} exceeds 2 GiB cap')
			}
			tensors[mn] = manifest.TensorMeta{
				name:   mn
				dtype:  dt
				shape:  meta.shape.clone()
				offset: u64(0)
				length: elems * stride
			}
		}
	}
	// Experts: map MoE layers from the manifest plan + index files.
	for ip in rel.expert_index_files {
		idx := exlr8_expert_index_load(ip)!
		shard_paths << ip
		plan := exlr8_manifest_layer(&exlr8_m, idx.layer) or {
			return error('EXLR8: expert layer ${idx.layer} is not in manifest ${mname}')
		}
		pre := if idx.hf_prefix.len > 0 { idx.hf_prefix } else { '${idx.tensor_prefix}${idx.layer}.' }
		mut valid_routed := idx.widths.clone()
		valid_routed << idx.stores
		mut valid_shared := idx.shared_widths.clone()
		valid_shared << idx.shared_stores
		if plan.gate.len != idx.n_routed_experts || plan.up.len != idx.n_routed_experts
			|| plan.down.len != idx.n_routed_experts {
			return error('EXLR8: manifest layer ${idx.layer} expert count does not match index file')
		}
		if plan.shared_gate.len != idx.units || plan.shared_up.len != idx.units {
			return error('EXLR8: manifest layer ${idx.layer} shared width plan has ${plan.shared_gate.len}/${plan.shared_up.len} units, expected ${idx.units}')
		}
		for e in 0 .. idx.n_routed_experts {
			if plan.gate[e].len != idx.units || plan.up[e].len != idx.units {
				return error('EXLR8: manifest layer ${idx.layer} expert ${e} width plan has ${plan.gate[e].len}/${plan.up[e].len} units, expected ${idx.units}')
			}
			for u in 0 .. idx.units {
				exlr8_release_plan_token_check(plan.gate[e][u], valid_routed, 'layer ${idx.layer} expert ${e} gate unit ${u}')!
				exlr8_release_plan_token_check(plan.up[e][u], valid_routed, 'layer ${idx.layer} expert ${e} up unit ${u}')!
				exlr8_release_plan_token_check(plan.down[e], valid_routed, 'layer ${idx.layer} expert ${e} down')!
			}
		}
		for u in 0 .. idx.units {
			exlr8_release_plan_token_check(plan.shared_gate[u], valid_shared, 'layer ${idx.layer} shared gate unit ${u}')!
			exlr8_release_plan_token_check(plan.shared_up[u], valid_shared, 'layer ${idx.layer} shared up unit ${u}')!
		}
		exlr8_release_plan_token_check(plan.shared_down, valid_shared, 'layer ${idx.layer} shared down')!
		for e in 0 .. idx.n_routed_experts {
			for pi, pname in ['gate', 'up', 'down'] {
				key := idx.expert_names[pname] or { return error('EXLR8: missing expert name ${pname}') }
				hn := key.replace('{e}', e.str())
				full := '${pre}${hn}.weight'
				if full in tensors {
					return error('EXLR8: duplicate tensor ${full}')
				}
				shape := if pi == 2 { [i64(idx.hidden_size), i64(idx.intermediate_size)] } else { [i64(idx.intermediate_size), i64(idx.hidden_size)] }
				elems := u64(shape[0]) * u64(shape[1])
				if elems > u64(0x7fffffff) / 2 {
					return error('EXLR8: expert tensor ${full} exceeds 2 GiB cap')
				}
				tensors[full] = manifest.TensorMeta{
					name:   full
					dtype:  manifest.exlr8_decoded_f16
					shape:  shape
					offset: u64(0)
					length: elems * 2
				}
			}
		}
		for pi, pname in ['gate', 'up', 'down'] {
			key := idx.expert_names['shared.${pname}'] or { return error('EXLR8: missing shared expert name ${pname}') }
			full := '${pre}${key}.weight'
			if full in tensors {
				return error('EXLR8: duplicate tensor ${full}')
			}
			shape := if pi == 2 { [i64(idx.hidden_size), i64(idx.intermediate_size)] } else { [i64(idx.intermediate_size), i64(idx.hidden_size)] }
			elems := u64(shape[0]) * u64(shape[1])
			if elems > u64(0x7fffffff) / 2 {
				return error('EXLR8: expert tensor ${full} exceeds 2 GiB cap')
			}
			tensors[full] = manifest.TensorMeta{
				name:   full
				dtype:  manifest.exlr8_decoded_f16
				shape:  shape
				offset: u64(0)
				length: elems * 2
			}
		}
	}
	exlr8_reject_vision_tensors(tensors)!
	mut total_bytes := u64(0)
	for _, tm in tensors {
		total_bytes += tm.length
	}
	mut idx_map := map[string]manifest.TensorLoc{}
	mut sources := map[string]string{}
	for sp in shard_paths {
		sources[sp] = sp
	}
	// Build tensor index with the first shard path as a placeholder source; the
	// decoded preload binds each tensor through the EXLR8 decoder.
	placeholder := if shard_paths.len > 0 { shard_paths[0] } else { root }
	for name, tm in tensors {
		idx_map[name] = manifest.TensorLoc{
			shard_idx:   0
			shard_path:  placeholder
			data_offset: u64(0)
			meta:        tm
		}
	}
	return manifest.ModelManifest{
		dir:          root
		cfg:          cfg
		shards:       []manifest.SafetensorsFile{}
		total_bytes:  total_bytes
		tensor_index: idx_map
	}
}
