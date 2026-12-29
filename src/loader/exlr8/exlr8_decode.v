module exlr8

// EXLR8 model tensor decode session: dense matrices/vectors and routed/shared
// expert projections materialized to HF/engine orientation as f16 bits or f32.
// Decoding is deterministic and single-session-owned (not concurrently safe).

import cuda
import encoding.binary
import json2
import loader.fitq
import loader.manifest
import math
import os

pub struct Exlr8DenseRef {
pub:
	file_idx  int
	key       string
	is_vector bool
}

pub struct Exlr8ExpertRef {
pub:
	layer   int
	e       int // -1 shared, else routed expert index
	proj    int // 0 gate, 1 up, 2 down
	idx_idx int
}

pub struct Exlr8NativeExpertDecode {
pub:
	is_native bool
	f16       []u16
}

pub struct Exlr8DecodeSession {
pub mut:
	root          string
	manifest_name string
	rel           Exlr8Release
	manifest      manifest.ModelManifest
	manifest_json Exlr8Manifest
	dense_files   []Exlr8DenseFile
	dense_map     map[string]Exlr8DenseRef
	dense_sel     map[string]Exlr8DenseMatrix
	dense_verified map[int]bool
	expert_idx    []Exlr8ExpertIndex
	expert_map    map[string]Exlr8ExpertRef
	headers       map[string]manifest.SafetensorsFile
	header_validated map[string]bool
	dense_overlays   []map[string][]u8
	expert_overlays  []map[string][]u8
}

fn exlr8_dec_manifest_variants(root string) []string {
	mut names := map[string]bool{}
	for base in [os.join_path(root, 'manifests'), root] {
		if !os.is_dir(base) {
			continue
		}
		entries := os.ls(base) or {
			eprintln('[loader] WARN: exlr8_dec_manifest_variants ls ${base}: ${err}')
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
	mut out := []string{cap: names.len}
	for n, _ in names {
		out << n
	}
	out.sort()
	return out
}

pub fn exlr8_manifest_is_exlr8(m &manifest.ModelManifest) bool {
	for _, loc in m.tensor_index {
		if loc.meta.dtype == manifest.exlr8_decoded_f16 || loc.meta.dtype == manifest.exlr8_decoded_f32 {
			return true
		}
	}
	if exlr8_dir_is_release(m.dir) {
		return true
	}
	return false
}

pub const exlr8_dec_max_cached_headers = 4096

fn exlr8_dec_header(mut s Exlr8DecodeSession, path string) !manifest.SafetensorsFile {
	if path in s.headers {
		return s.headers[path]
	}
	h := manifest.open_safetensors_header(path)!
	if s.headers.len >= exlr8_dec_max_cached_headers {
		s.headers.clear()
	}
	s.headers[path] = h
	return h
}

// exlr8_dec_ensure_dense_verified verifies every dense matrix checksum in a
// dense file exactly once per decode session before any matrix data is used.
fn (mut s Exlr8DecodeSession) exlr8_dec_ensure_dense_verified(ref Exlr8DenseRef) ! {
	if s.dense_verified.len > s.dense_files.len {
		s.dense_verified.clear()
	}
	if ref.file_idx in s.dense_verified {
		return
	}
	exlr8_dense_file_verify_checksums(&s.dense_files[ref.file_idx])!
	s.dense_verified[ref.file_idx] = true
}

fn exlr8_dec_vocab_names(df &Exlr8DenseFile) !map[string]string {
	mut vocab_names := map[string]string{}
	if 'hf_names' in df.header.metadata {
		raw := json2.decode[json2.Any](df.header.metadata['hf_names']) or {
			return error('EXLR8 ${df.path}: hf_names is not valid JSON')
		}
		obj := match raw {
			map[string]json2.Any { raw as map[string]json2.Any }
			else { return error('EXLR8 ${df.path}: hf_names must be an object') }
		}
		for k, v in obj {
			vocab_names[k] = match v {
				string { v as string }
				else { return error('EXLR8 ${df.path}: hf_names[${k}] must be a string') }
			}
		}
	} else {
		vocab_names['embed_tokens'] = 'model.embed_tokens'
		vocab_names['lm_head'] = 'lm_head'
		vocab_names['norm.weight'] = 'model.norm.weight'
	}
	return vocab_names
}

pub const exlr8_dec_max_overlays = 4096

fn (mut s Exlr8DecodeSession) exlr8_dec_build_overlays() ! {
	if s.dense_files.len > exlr8_dec_max_overlays {
		return error('EXLR8: dense_files count ${s.dense_files.len} exceeds cap ${exlr8_dec_max_overlays}')
	}
	if s.expert_idx.len > exlr8_dec_max_overlays {
		return error('EXLR8: expert_idx count ${s.expert_idx.len} exceeds cap ${exlr8_dec_max_overlays}')
	}
	s.dense_overlays.clear()
	s.dense_overlays = []map[string][]u8{cap: s.dense_files.len}
	for _ in s.dense_files {
		if s.dense_overlays.len < exlr8_dec_max_overlays {
			s.dense_overlays << map[string][]u8{}
		}
	}
	s.expert_overlays.clear()
	s.expert_overlays = []map[string][]u8{cap: s.expert_idx.len}
	for _ in s.expert_idx {
		if s.expert_overlays.len < exlr8_dec_max_overlays {
			s.expert_overlays << map[string][]u8{}
		}
	}
	if s.manifest_json.qheal.len > 0 {
		for _, ov in s.manifest_json.qheal {
			if ov.scope.starts_with('dense.L') {
				layer := exlr8_manifest_parse_lnn(ov.scope[6..], ov.full_name)!
				basename := 'exlr8-dense-${layer:03d}.safetensors'
				mut found := -1
				for i, df in s.dense_files {
					if os.file_name(df.path) == basename {
						found = i
						break
					}
				}
				if found < 0 {
					return error('EXLR8 ${ov.full_name}: target dense file ${basename} is not loaded')
				}
				s.dense_overlays[found][ov.stored] = ov.data.clone()
			} else if ov.scope == 'vocab' {
				mut found := -1
				for i, df in s.dense_files {
					if os.file_name(df.path) == 'exlr8-vocab.safetensors' {
						found = i
						break
					}
				}
				if found < 0 {
					return error('EXLR8 ${ov.full_name}: target vocab file is not loaded')
				}
				s.dense_overlays[found][ov.stored] = ov.data.clone()
			} else if ov.scope.starts_with('extra.') {
				ename := ov.scope[6..]
				basename := 'exlr8-extra-${ename}.safetensors'
				mut found := -1
				for i, df in s.dense_files {
					if os.file_name(df.path) == basename {
						found = i
						break
					}
				}
				if found < 0 {
					return error('EXLR8 ${ov.full_name}: target extra file ${basename} is not loaded')
				}
				s.dense_overlays[found][ov.stored] = ov.data.clone()
			} else if ov.scope.starts_with('experts.L') {
				layer := exlr8_manifest_parse_lnn(ov.scope[8..], ov.full_name)!
				mut found := -1
				for i, ix in s.expert_idx {
					if ix.layer == layer {
						found = i
						break
					}
				}
				if found < 0 {
					return error('EXLR8 ${ov.full_name}: target expert layer ${layer} is not loaded')
				}
				s.expert_overlays[found][ov.stored] = ov.data.clone()
			} else {
				return error('EXLR8 ${ov.full_name}: invalid qheal scope ${ov.scope}')
			}
		}
	}
	for i in 0 .. s.expert_idx.len {
		mut ix := s.expert_idx[i]
		ix.qheal = s.expert_overlays[i]
		s.expert_idx[i] = ix
	}
}

// exlr8_decode_session_open_named opens a decode session for one manifest
// variant. Decoding is deterministic; a session is not concurrently safe.
pub fn exlr8_decode_session_open_named(root string, m &manifest.ModelManifest, manifest_name string) !Exlr8DecodeSession {
	rel := exlr8_release_discover(root)!
	exlr8_dec_verify_release_hashes(root, &rel)!
	mjson := exlr8_manifest_load(root, manifest_name)!
	exlr8_reject_unsupported_tp_slices(root, &rel, &mjson)!
	mut s := Exlr8DecodeSession{
		root:          root
		manifest_name: manifest_name
		rel:           rel
		manifest:      *m
		manifest_json: mjson
	}
	resolved := exlr8_release_resolve_dense(&rel, mjson.dense_overrides)!
	for p in resolved {
		df := exlr8_dense_file_load(p)!
		idx := s.dense_files.len
		widths := if df.has_layer && (df.contents == 'dense' || df.contents == '') && (df.group == '' || df.group == 'layers') { exlr8_manifest_dense_widths(&mjson, df.layer) } else { map[string]string{} }
		selected := exlr8_dense_select(&df, widths)!
		is_vocab := df.contents == 'vocab' || os.file_name(p) == 'exlr8-vocab.safetensors'
		mut pre := ''
		if !is_vocab {
			if df.hf_prefix.len > 0 {
				pre = df.hf_prefix
			} else if df.tensor_prefix.len > 0 && df.has_layer {
				pre = '${df.tensor_prefix}${df.layer}.'
			} else if df.has_layer && (df.group == '' || df.group == 'layers') {
				pre = 'model.layers.${df.layer}.'
			}
		}
		mut vocab_names := map[string]string{}
		if is_vocab {
			vocab_names = exlr8_dec_vocab_names(&df)!
		}
		for stored, mtx in selected {
			mn := if is_vocab { vocab_names[stored] or { stored } } else { '${pre}${stored}' }
			if mn in s.dense_map {
				return error('EXLR8: duplicate decoded tensor ${mn}')
			}
			s.dense_map[mn] = Exlr8DenseRef{
				file_idx:  idx
				key:       stored
				is_vector: false
			}
			s.dense_sel[mn] = mtx
		}
		for vn in df.vectors {
			mn := if is_vocab { vocab_names[vn] or { vn } } else { '${pre}${vn}' }
			if mn in s.dense_map {
				return error('EXLR8: duplicate decoded tensor ${mn}')
			}
			s.dense_map[mn] = Exlr8DenseRef{
				file_idx:  idx
				key:       vn
				is_vector: true
			}
		}
		s.dense_files << df
	}
	for ip in rel.expert_index_files {
		idx := exlr8_expert_index_load(ip)!
		layer_pos := s.expert_idx.len
		pre := if idx.hf_prefix.len > 0 { idx.hf_prefix } else { '${idx.tensor_prefix}${idx.layer}.' }
		for e in 0 .. idx.n_routed_experts {
			for pi, pname in ['gate', 'up', 'down'] {
				key := idx.expert_names[pname] or { return error('EXLR8: missing expert name ${pname}') }
				full := '${pre}${key.replace('{e}', e.str())}.weight'
				if full in s.expert_map {
					return error('EXLR8: duplicate expert tensor ${full}')
				}
				s.expert_map[full] = Exlr8ExpertRef{
					layer:   idx.layer
					e:       e
					proj:    pi
					idx_idx: layer_pos
				}
			}
		}
		for pi, pname in ['gate', 'up', 'down'] {
			key := idx.expert_names['shared.${pname}'] or {
				return error('EXLR8: missing shared expert name ${pname}')
			}
			full := '${pre}${key}.weight'
			if full in s.expert_map {
				return error('EXLR8: duplicate expert tensor ${full}')
			}
			s.expert_map[full] = Exlr8ExpertRef{
				layer:   idx.layer
				e:       -1
				proj:    pi
				idx_idx: layer_pos
			}
		}
		s.expert_idx << idx
	}
	s.exlr8_dec_build_overlays()!
	for name, loc in m.tensor_index {
		if loc.meta.dtype != manifest.exlr8_decoded_f16 && loc.meta.dtype != manifest.exlr8_decoded_f32 {
			continue
		}
		if name !in s.dense_map && name !in s.expert_map {
			return error('EXLR8: manifest tensor ${name} has no EXLR8 decode source')
		}
	}
	return s
}

// exlr8_decode_session_open opens a session for the single manifest variant in
// the release. Multiple variants are ambiguous and rejected.
pub fn exlr8_decode_session_open(root string, m &manifest.ModelManifest) !Exlr8DecodeSession {
	variants := exlr8_dec_manifest_variants(root)
	if variants.len == 0 {
		return error('EXLR8: no manifest variant under ${root}')
	}
	if variants.len > 1 {
		return error('EXLR8: multiple manifest variants under ${root}; use exlr8_decode_session_open_named')
	}
	return exlr8_decode_session_open_named(root, m, variants[0])
}

fn exlr8_dec_to_f16_bits(vals []f32, ctx string) ![]u16 {
	_ = ctx
	// EXLR8 stores raw E8M0/fp8 values; extreme legal encodings saturate to
	// +/-Inf under the upstream f32/f16 cast, so decode preserves them
	// exactly instead of treating them as corrupt.
	return exlr8_dense_to_f16_bits(vals)
}

pub fn exlr8_dec_check_f32(vals []f32, ctx string) ! {
	for i, v in vals {
		if math.is_nan(v) || math.is_inf(v, 0) {
			return error('EXLR8 ${ctx}: non-finite decoded value at index ${i}')
		}
	}
}

fn exlr8_dec_check_no_nan_f32(vals []f32, ctx string) ! {
	for i, v in vals {
		if math.is_nan(v) {
			return error('EXLR8 ${ctx}: NaN decoded value at index ${i}')
		}
	}
}

fn exlr8_dec_vector_f32(mut s Exlr8DecodeSession, ref Exlr8DenseRef, name string) ![]f32 {
	df := s.dense_files[ref.file_idx]
	meta := df.header.tensors[ref.key] or { return error('EXLR8: vector ${name} absent') }
	mut raw := []u8{}
	mut has_ov := false
	if ref.file_idx >= 0 && ref.file_idx < s.dense_overlays.len {
		ovmap := s.dense_overlays[ref.file_idx]
		if ref.key in ovmap {
			raw = ovmap[ref.key].clone()
			has_ov = true
		}
	}
	if has_ov {
		elems := exlr8_dense_tensor_elems(meta)!
		dsize := exlr8_tensor_dtype_size(meta.dtype)!
		if dsize != 0 && elems > ~u64(0) / dsize {
			return error('EXLR8: vector ${name} byte length overflows u64')
		}
		if u64(raw.len) != elems * dsize {
			return error('EXLR8: overlay vector ${name} byte length ${raw.len} != ${elems * dsize}')
		}
	} else {
		raw = exlr8_read_tensor_bytes(&df.header, ref.key)!
	}
	mut out := []f32{}
	if meta.dtype == 'F16' {
		if raw.len % 2 != 0 {
			return error('EXLR8: vector ${name} F16 byte length ${raw.len} is odd')
		}
		out = []f32{cap: raw.len / 2}
		for i in 0 .. raw.len / 2 {
			out << fitq.fitq_f16_to_f32(binary.little_endian_u16(raw[i * 2..i * 2 + 2]))
		}
	} else if meta.dtype == 'BF16' {
		if raw.len % 2 != 0 {
			return error('EXLR8: vector ${name} BF16 byte length ${raw.len} is odd')
		}
		out = []f32{cap: raw.len / 2}
		for i in 0 .. raw.len / 2 {
			out << fitq.fitq_bf16_to_f32(binary.little_endian_u16(raw[i * 2..i * 2 + 2]))
		}
	} else if meta.dtype == 'F32' {
		if raw.len % 4 != 0 {
			return error('EXLR8: vector ${name} F32 byte length ${raw.len} is not a multiple of 4')
		}
		out = []f32{cap: raw.len / 4}
		for i in 0 .. raw.len / 4 {
			out << math.f32_from_bits(binary.little_endian_u32(raw[i * 4..i * 4 + 4]))
		}
	} else {
		return error('EXLR8: vector ${name} has unsupported dtype ${meta.dtype}')
	}
	if out.len == 0 {
		return error('EXLR8: vector ${name} is empty')
	}
	return out
}

pub fn exlr8_dec_slice(header &manifest.SafetensorsFile, tensor string, off i64, len i64) ![]u8 {
	// Unit offsets in expert index files are absolute file offsets.
	meta := header.tensors[tensor] or { return error('EXLR8 ${header.path}: missing tensor ${tensor}') }
	if meta.offset > ~u64(0) - header.data_offset || meta.length > ~u64(0) - (header.data_offset + meta.offset) {
		return error('EXLR8 ${header.path}: tensor ${tensor} data range overflows')
	}
	data_start := header.data_offset + meta.offset
	data_end := data_start + meta.length
	if off < 0 || len < 0 || u64(off) < data_start || u64(off) > data_end
		|| u64(len) > data_end - u64(off) {
		return error('EXLR8 ${header.path}: slice ${off}+${len} outside ${tensor}')
	}
	if len > i64(0x7fffffff) {
		return error('EXLR8 ${header.path}: slice length ${len} exceeds 2 GiB cap')
	}
	mut f := os.open(header.path)!
	defer {
		f.close()
	}
	raw := f.read_bytes_at(int(len), u64(off))
	if u64(raw.len) != u64(len) {
		return error('EXLR8 ${header.path}: short read of ${tensor}')
	}
	return raw
}

fn exlr8_dec_proj_name(proj int) string {
	return match proj {
		0 { 'gate' }
		1 { 'up' }
		else { 'down' }
	}
}

fn exlr8_dec_cb_for_unit(header &manifest.SafetensorsFile, prefix string, pname string, j int) !(string, []u8) {
	tbase := '${prefix}trellis.${pname}'
	if tbase in header.tensors {
		if 'codebook' in header.metadata {
			txt := header.metadata['codebook']
			if txt == 'mix' {
				return error('EXLR8 ${header.path}: mixed codebook metadata with bare tensor ${tbase}')
			}
			exlr8_check_codebook_text('mcg', txt) or {
				return error('EXLR8 ${header.path}: ${err}')
			}
		}
		return 'mcg', []u8{}
	}
	mut cb_name := ''
	mut found := 0
	for tn, _ in header.tensors {
		if tn.starts_with('${tbase}.') {
			found++
			cb_name = tn['${tbase}.'.len..]
		}
	}
	if found == 0 {
		return error('EXLR8 ${header.path}: no trellis tensor for ${tbase}')
	}
	if found > 1 {
		return error('EXLR8 ${header.path}: multiple codebook tensors for ${tbase}')
	}
	if cb_name == 'mix' {
		if (header.metadata['codebook'] or { '' }) != 'mix' {
			return error('EXLR8 ${header.path}: ${tbase}.mix tensor without codebook=mix metadata')
		}
		names_txt := header.metadata['codebooks'] or {
			return error('EXLR8 ${header.path}: mixed codebook file lacks codebooks metadata')
		}
		names := exlr8_parse_codebook_list(names_txt) or {
			return error('EXLR8 ${header.path}: ${err}')
		}
		cb_tensor := '${prefix}trellis.codebook'
		if cb_tensor !in header.tensors {
			return error('EXLR8 ${header.path}: mixed file lacks ${cb_tensor}')
		}
		raw_cb := exlr8_read_tensor_bytes(header, cb_tensor)!
		if j < 0 || j >= raw_cb.len {
			return error('EXLR8 ${header.path}: ${cb_tensor} has no id for expert ${j}')
		}
		cid := raw_cb[j]
		if int(cid) >= names.len {
			return error('EXLR8 ${header.path}: codebook id ${cid} has no name')
		}
		return names[cid], [u8(cid)]
	}
	if !exlr8_is_known_codebook(cb_name) {
		return error('EXLR8 ${header.path}: codebook ${cb_name} is not supported')
	}
	if 'codebook' !in header.metadata {
		return error('EXLR8 ${header.path}: tensor ${tbase}.${cb_name} requires codebook metadata')
	}
	txt := header.metadata['codebook']
	if txt == 'mix' {
		return error('EXLR8 ${header.path}: codebook=mix metadata with single-codebook tensor ${tbase}.${cb_name}')
	}
	exlr8_check_codebook_text(cb_name, txt) or {
		return error('EXLR8 ${header.path}: ${err}')
	}
	return cb_name, []u8{}
}

fn exlr8_dec_validate_expert_header(idx &Exlr8ExpertIndex, token string, is_store bool, h &manifest.SafetensorsFile) ! {
	exlr8_format_from_metadata(h.metadata)!
	exlr8_scheme_from_metadata(h.metadata)!
	if 'layer' !in h.metadata {
		return error('EXLR8 ${h.path}: expert file metadata missing layer')
	}
	layer := exlr8_meta_int(h.metadata, 'layer', -1)!
	if layer != idx.layer {
		return error('EXLR8 ${h.path}: expert file layer ${layer} != index layer ${idx.layer}')
	}
	index_file := h.metadata['index_file'] or { '' }
	if index_file.len == 0 {
		return error('EXLR8 ${h.path}: expert file metadata missing index_file')
	}
	if index_file != os.file_name(idx.path) {
		return error('EXLR8 ${h.path}: index_file ${index_file} != ${os.file_name(idx.path)}')
	}
	guo := h.metadata['gate_up_order'] or { '' }
	if guo != 'grouped' {
		return error('EXLR8 ${h.path}: gate_up_order "${guo}" != grouped')
	}
	doo := h.metadata['down_order'] or { '' }
	if doo != 'item128' {
		return error('EXLR8 ${h.path}: down_order "${doo}" != item128')
	}
	mut pad_halves := false
	if 'pad_halves' in h.metadata {
		pv := h.metadata['pad_halves'].trim_space()
		if pv == 'true' {
			pad_halves = true
		} else if pv != 'false' {
			return error('EXLR8 ${h.path}: pad_halves "${pv}" is not true/false')
		}
	}
	e_count := idx.n_routed_experts
	u := idx.units
	hid := idx.hidden_size
	routed_present := if is_store { token in idx.stores } else { token in idx.widths }
	shared_present := if is_store { token in idx.shared_stores } else { token in idx.shared_widths }
	if !routed_present && !shared_present {
		return error('EXLR8 ${h.path}: ${token} is not stored by layer ${idx.layer}')
	}
	if is_store {
		if !exlr8_is_native_store(token) {
			return error('EXLR8 ${h.path}: ${token} is not a native store')
		}
		if 'store' in h.metadata && h.metadata['store'] != token {
			return error('EXLR8 ${h.path}: store metadata ${h.metadata['store']} != ${token}')
		}
		if pad_halves {
			return error('EXLR8 ${h.path}: native store ${token} must not set pad_halves')
		}
		mut b := i64(0)
		if token == 'mxfp4' {
			b = i64(hid) * 68
		} else {
			b = i64(hid) * 128 + i64(hid) / 8
		}
		if b <= 0 || b > i64(0x7fffffff) {
			return error('EXLR8 ${h.path}: native unit bytes ${b} out of range')
		}
		for p in ['gate', 'up', 'down'] {
			if routed_present {
				rname := '${token}.${p}'
				exlr8_dense_require_tensor(h, rname, 'U8', [i64(e_count) * i64(u) * b])!
			}
			if shared_present {
				sname := 'shared.${token}.${p}'
				exlr8_dense_require_tensor(h, sname, 'U8', [i64(u) * b])!
			}
		}
		return
	}
	k4 := exlr8_name_width(token)!
	if exlr8_width_name(k4) != token {
		return error('EXLR8 ${h.path}: non-canonical width token ${token}')
	}
	if 'k' !in h.metadata {
		return error('EXLR8 ${h.path}: trellis file metadata missing k')
	}
	ktxt := h.metadata['k'].trim_space()
	pk4 := exlr8_parse_width(ktxt) or {
		return error('EXLR8 ${h.path}: invalid k metadata "${ktxt}"')
	}
	if pk4 != k4 {
		return error('EXLR8 ${h.path}: k metadata ${ktxt} does not match width ${token}')
	}
	mut found := map[string]bool{}
	for tn, _ in h.tensors {
		if tn.starts_with('__pad.') {
			continue
		}
		mut rest := tn
		if rest.starts_with('shared.') {
			rest = rest[7..]
		}
		parts := rest.split('.')
		if parts.len >= 2 && parts[0] == 'trellis' && parts[1] in ['gate', 'up', 'down'] {
			cb := if parts.len > 2 { parts[2..].join('.') } else { 'mcg' }
			found[cb] = true
		}
	}
	if found.len != 1 {
		mut keys := found.keys()
		keys.sort()
		return error('EXLR8 ${h.path}: trellis tensors name codebooks ${keys}')
	}
	cb := found.keys()[0]
	cbm_present := 'codebook' in h.metadata
	cb_txt := h.metadata['codebook'] or { '' }
	if cb == 'mix' {
		if !cbm_present || cb_txt != 'mix' {
			return error('EXLR8 ${h.path}: .mix tensors require codebook=mix metadata, got "${cb_txt}"')
		}
		if 'codebooks' !in h.metadata {
			return error('EXLR8 ${h.path}: mixed file lacks codebooks metadata')
		}
		names := exlr8_parse_codebook_list(h.metadata['codebooks']) or {
			return error('EXLR8 ${h.path}: ${err}')
		}
		for n in names {
			exlr8_check_width(k4, n)!
		}
		if routed_present {
			exlr8_dense_require_tensor(h, 'trellis.codebook', 'U8', [i64(e_count)])!
			rraw := exlr8_read_tensor_bytes(h, 'trellis.codebook')!
			for c in rraw {
				if int(c) >= names.len {
					return error('EXLR8 ${h.path}: trellis.codebook id ${c} has no codebook name')
				}
			}
		}
		if shared_present {
			exlr8_dense_require_tensor(h, 'shared.trellis.codebook', 'U8', [1])!
			sraw := exlr8_read_tensor_bytes(h, 'shared.trellis.codebook')!
			for c in sraw {
				if int(c) >= names.len {
					return error('EXLR8 ${h.path}: shared.trellis.codebook id ${c} has no codebook name')
				}
			}
		}
	} else if exlr8_is_known_codebook(cb) {
		if cbm_present {
			exlr8_check_codebook_text(cb, cb_txt) or {
				return error('EXLR8 ${h.path}: ${err}')
			}
		} else if cb != 'mcg' {
			return error('EXLR8 ${h.path}: codebook ${cb} requires codebook metadata')
		}
		if 'codebooks' in h.metadata {
			return error('EXLR8 ${h.path}: codebooks metadata is only valid in mixed files')
		}
		exlr8_check_width(k4, cb)!
	} else {
		return error('EXLR8 ${h.path}: codebook ${cb} is not supported')
	}
	if exlr8_format_from_metadata(h.metadata)! == exlr8_format_v2 {
		if cb != 'mcg' {
			return error('EXLR8 ${h.path}: v4 feature codebook ${cb} in an exlr8-v2 file')
		}
		if k4 != 8 && k4 != 12 && k4 != 16 {
			return error('EXLR8 ${h.path}: v4 feature width ${token} in an exlr8-v2 file')
		}
	}
	tile_b := i64(exlr8_tile_bytes(k4))
	if i64(hid) > (i64(0x7fffffff) * 2) / tile_b {
		return error('EXLR8 ${h.path}: hidden_size ${hid} overflows trellis unit bytes')
	}
	b := i64(hid) * tile_b / 2
	mut stride := b
	if pad_halves {
		stride = ((b + 65535) / 65536) * 65536
	}
	if stride <= 0 || stride > i64(0x7fffffff) {
		return error('EXLR8 ${h.path}: unit stride ${stride} out of range')
	}
	suffix := if cb == 'mcg' { '' } else { '.' + cb }
	for p in ['gate', 'up', 'down'] {
		if routed_present {
			rname := 'trellis.${p}${suffix}'
			exlr8_dense_require_tensor(h, rname, 'U8', [i64(e_count) * i64(u) * stride])!
		}
		if shared_present {
			sname := 'shared.trellis.${p}${suffix}'
			exlr8_dense_require_tensor(h, sname, 'U8', [i64(u) * stride])!
		}
	}
}

fn exlr8_dec_expert_header(mut s Exlr8DecodeSession, idx &Exlr8ExpertIndex, token string, is_store bool, path string) !manifest.SafetensorsFile {
	h := exlr8_dec_header(mut s, path)!
	if path !in s.header_validated {
		exlr8_dec_validate_expert_header(idx, token, is_store, &h)!
		if s.header_validated.len >= exlr8_dec_max_cached_headers {
			s.header_validated.clear()
		}
		s.header_validated[path] = true
	}
	return h
}

fn exlr8_dec_qheal_f16_slice(raw []u8, row int, row_len int, col_start int, count int, ctx string) ![]f32 {
	if row < 0 || row_len <= 0 || col_start < 0 || count < 0 {
		return error('EXLR8 ${ctx}: invalid qheal slice bounds')
	}
	if raw.len % 2 != 0 {
		return error('EXLR8 ${ctx}: qheal F16 byte length is odd')
	}
	total := raw.len / 2
	if total % row_len != 0 {
		return error('EXLR8 ${ctx}: qheal tensor rows do not divide evenly')
	}
	start := row * row_len + col_start
	if row >= total / row_len || col_start > row_len || count > row_len - col_start
		|| start < 0 || count > total - start {
		return error('EXLR8 ${ctx}: qheal slice out of bounds')
	}
	mut out := []f32{len: count}
	for i in 0 .. count {
		off := (start + i) * 2
		bits := u16(raw[off]) | (u16(raw[off + 1]) << 8)
		out[i] = fitq.fitq_f16_to_f32(bits)
	}
	return out
}

// exlr8_expert_decode_unit_opt decodes one 128-channel unit of an expert projection
// to (in, out) fp32 matching upstream ExpertLayer.half: gate/up (H,128), down
// (128,H). When allow_gpu_f16_native is false (decode_f32), native stores decode
// in full f32 precision to avoid premature f16 saturation of finite values > 65504.
fn exlr8_expert_decode_unit_opt(idx &Exlr8ExpertIndex, block &Exlr8ExpertBlock, trellis_header &manifest.SafetensorsFile, store_header &manifest.SafetensorsFile, e int, proj int, unit int, stream cuda.Stream, allow_gpu_f16_native bool) ![]f32 {
	if proj < 0 || proj > 2 {
		return error('EXLR8: invalid projection ${proj}')
	}
	pname := exlr8_dec_proj_name(proj)
	j := if e < 0 { 0 } else { e }
	if j < 0 || j >= block.entries {
		return error('EXLR8: expert ${e} out of range for ${block.token}')
	}
	off, len := exlr8_expert_block_entry(block, e, proj, unit)!
	prefix := block.prefix
	expected := exlr8_expert_block_checksum(block, e, proj, unit)!
	if block.is_store {
		tname := '${prefix}${block.token}.${pname}'
		if tname !in store_header.tensors {
			return error('EXLR8 ${store_header.path}: no tensor ${tname}')
		}
		exlr8_expert_validate_unit_bounds(store_header, tname, off, len)!
		raw := exlr8_dec_slice(store_header, tname, off, len)!
		exlr8_expert_checksum_verify(raw, []f32{}, []f32{}, []u8{}, expected)!
		// Native units decode in HF (out,in): gate/up (128,H), down (H,128).
		mut native := []f32{}
		if allow_gpu_f16_native && exlr8_gpu_available() {
			exlr8_validate_native_unit_bytes(raw, block.token, pname, idx.hidden_size)!
			store_id := if block.token == exlr8_native_mxfp4 { 0 } else if block.token == exlr8_native_fp8b32 { 1 } else {
				return error('EXLR8 GPU native decode: unknown native store ${block.token}')
			}
			bits := exlr8_gpu_native_unit_dequant_f16(raw, store_id, proj, idx.hidden_size, stream)!
			native = []f32{len: bits.len}
			for i, b in bits {
				native[i] = fitq.fitq_f16_to_f32(b)
			}
		} else {
			native = exlr8_decode_native_unit(raw, block.token, pname, idx.hidden_size)!
		}
		// Normalize to the canonical (in,out) unit layout returned by both
		// native and trellis units: gate/up (H,128), down (128,H).
		if proj == 2 {
			return exlr8_transpose_f32(native, idx.hidden_size, 128)!
		}
		return exlr8_transpose_f32(native, 128, idx.hidden_size)!
	}
	k4 := exlr8_name_width(block.token)!
	cb_name, extra := exlr8_dec_cb_for_unit(trellis_header, prefix, pname, j)!
	exlr8_check_width(k4, cb_name)!
	cb := exlr8_codebook_from_name(cb_name)!
	tname := if extra.len > 0 { '${prefix}trellis.${pname}.mix' } else if cb_name == 'mcg' { '${prefix}trellis.${pname}' } else { '${prefix}trellis.${pname}.${cb_name}' }
	if tname !in trellis_header.tensors {
		return error('EXLR8 ${trellis_header.path}: no tensor ${tname}')
	}
	expected_len := i64(idx.hidden_size * exlr8_tile_bytes(k4) / 2)
	if len != expected_len {
		return error('EXLR8 ${trellis_header.path}: unit length ${len} != ${expected_len}')
	}
	exlr8_expert_validate_unit_bounds(trellis_header, tname, off, len)!
	raw := exlr8_dec_slice(trellis_header, tname, off, len)!
	h := idx.hidden_size
	i_dim := idx.intermediate_size
	blocks := idx.units
	// Channel slice is over the intermediate dim I (one 128-slice per unit).
	c0 := j * i_dim + 128 * unit
	if c0 + 128 > i_dim * block.entries {
		return error('EXLR8: side vector channel slice out of range')
	}
	mut chan := []f32{}
	mut blk := []f32{}
	if proj == 2 {
		if c0 + 128 > block.down_suh.len {
			return error('EXLR8: down.suh too short for expert ${j}')
		}
		chan = block.down_suh[c0..c0 + 128]
		if j * blocks + blocks > block.down_sv_block.len {
			return error('EXLR8: down.sv_block too short for expert ${j}')
		}
		blk = block.down_sv_block[j * blocks..(j + 1) * blocks]
	} else {
		svh := if proj == 0 { block.gate_svh } else { block.up_svh }
		su := if proj == 0 { block.gate_su_block } else { block.up_su_block }
		if c0 + 128 > svh.len {
			return error('EXLR8: ${pname}.svh too short for expert ${j}')
		}
		chan = svh[c0..c0 + 128]
		if i64(j) * i64(blocks) + i64(blocks) > i64(su.len) {
			return error('EXLR8: ${pname}.su_block too short for expert ${j}')
		}
		blk = su[j * blocks..(j + 1) * blocks]
	}
	exlr8_expert_checksum_verify(raw, chan, blk, extra, expected)!
	if idx.qheal.len > 0 {
		base_key := '${block.prefix}${block.token}'
		chan_key := if proj == 2 { '${base_key}.down.suh' } else { '${base_key}.${pname}.svh' }
		blk_key := if proj == 2 { '${base_key}.down.sv_block' } else { '${base_key}.${pname}.su_block' }
		if chan_key in idx.qheal {
			chan = exlr8_dec_qheal_f16_slice(idx.qheal[chan_key], j, idx.intermediate_size,
				128 * unit, 128, '${chan_key} expert ${j} unit ${unit}')!
		}
		if blk_key in idx.qheal {
			blk = exlr8_dec_qheal_f16_slice(idx.qheal[blk_key], j, idx.units, 0, idx.units,
				'${blk_key} expert ${j}')!
		}
	}
	if proj == 2 {
		t := if exlr8_gpu_available() { exlr8_gpu_tiles_in_major(raw, k4, h, cb)! } else { exlr8_tiles_in_major(raw, k4, h, cb)! }
		if idx.signs_out.len != h {
			return error('EXLR8: signs.out length ${idx.signs_out.len} != H ${h}')
		}
		svh := exlr8_side_signs_block(idx.signs_out, blk, h)!
		return exlr8_reconstruct_f32(t, 128, h, chan, svh)!
	}
	t := if exlr8_gpu_available() { exlr8_gpu_tiles_out_major(raw, k4, h, 128, cb)! } else { exlr8_tiles_out_major(raw, k4, h, 128, cb)! }
	if idx.signs_in.len != h {
		return error('EXLR8: signs.in length ${idx.signs_in.len} != H ${h}')
	}
	suh := exlr8_side_signs_block(idx.signs_in, blk, h)!
	return exlr8_reconstruct_f32(t, h, 128, suh, chan)!
}

fn exlr8_dec_resolve_width(plan_token string, avail []string, unit int, units int, ctx string) !string {
	tok := plan_token.trim_space()
	if tok.len == 0 {
		return error('EXLR8: ${ctx}: empty width token')
	}
	if tok !in avail {
		return error('EXLR8: ${ctx}: token ${tok} is not stored by the layer')
	}
	if !exlr8_is_native_store(tok) {
		// width tokens are canonicalized by the manifest parser / index metadata
		k4 := exlr8_name_width(tok)!
		if exlr8_width_name(k4) != tok {
			return error('EXLR8: ${ctx}: non-canonical width token ${tok}')
		}
	}
	_ = unit
	_ = units
	return tok
}

// exlr8_dec_expert_tokens resolves the per-unit width/store token plan for one
// routed/shared expert projection.
fn exlr8_dec_expert_tokens(mut s Exlr8DecodeSession, name string, ref Exlr8ExpertRef, idx &Exlr8ExpertIndex, pname string) ![]string {
	plan := exlr8_manifest_layer(&s.manifest_json, idx.layer) or {
		return error('EXLR8: manifest has no layer ${idx.layer}')
	}
	avail := if ref.e < 0 {
		mut a := idx.shared_widths.clone()
		a << idx.shared_stores
		a
	} else {
		mut a := idx.widths.clone()
		a << idx.stores
		a
	}
	mut tokens := []string{len: idx.units}
	for u in 0 .. idx.units {
		mut tok := ''
		if ref.proj == 2 {
			if ref.e < 0 {
				tok = plan.shared_down
			} else {
				if ref.e >= plan.down.len {
					return error('EXLR8: manifest down widths too short')
				}
				tok = plan.down[ref.e]
			}
		} else {
			mut arr := if ref.e < 0 {
				if ref.proj == 0 { plan.shared_gate } else { plan.shared_up }
			} else {
				if ref.e >= plan.gate.len || ref.e >= plan.up.len {
					return error('EXLR8: manifest ${pname} widths too short')
				}
				if ref.proj == 0 { plan.gate[ref.e] } else { plan.up[ref.e] }
			}
			if arr.len == 0 {
				return error('EXLR8: manifest ${pname} widths empty for expert ${ref.e}')
			}
			if arr.len != idx.units {
				return error('EXLR8: manifest ${pname} widths for expert ${ref.e} have ${arr.len} units, expected ${idx.units}')
			}
			tok = arr[u]
		}
		tokens[u] = exlr8_dec_resolve_width(tok, avail, u, idx.units, '${name} unit ${u}')!
	}
	return tokens
}

// exlr8_decode_expert_projection decodes one routed/shared expert projection
// as HF (out,in) fp32: gate/up (I,H), down (H,I).
fn (mut s Exlr8DecodeSession) decode_expert_projection(name string) ![]f32 {
	return s.decode_expert_projection_stream(name, cuda.Stream(unsafe { nil }))
}

pub fn (mut s Exlr8DecodeSession) decode_expert_projection_stream(name string, stream cuda.Stream) ![]f32 {
	return s.decode_expert_projection_opt(name, stream, true)
}

fn (mut s Exlr8DecodeSession) decode_expert_projection_opt(name string, stream cuda.Stream, allow_gpu_f16_native bool) ![]f32 {
	ref := s.expert_map[name] or { return error('EXLR8: tensor ${name} is not an EXLR8 expert') }
	idx := s.expert_idx[ref.idx_idx]
	pname := exlr8_dec_proj_name(ref.proj)
	tokens := exlr8_dec_expert_tokens(mut s, name, ref, &idx, pname)!
	mut parts := [][]f32{}
	layer_base := '${s.root}/experts/exlr8-layer-${idx.layer:03d}'
	for u in 0 .. idx.units {
		tok := tokens[u]
		is_store := exlr8_is_native_store(tok)
		block_key := if ref.e < 0 { 'shared.${tok}' } else { tok }
		block := idx.blocks[block_key] or {
			return error('EXLR8: layer ${idx.layer} has no block ${block_key}')
		}
		if block.is_store != is_store {
			return error('EXLR8: layer ${idx.layer} block ${block_key} store mismatch')
		}
		mut th := manifest.SafetensorsFile{}
		mut sh := manifest.SafetensorsFile{}
		if is_store {
			sh = exlr8_dec_expert_header(mut s, &idx, tok, true, '${layer_base}.${tok}.safetensors')!
		} else {
			th = exlr8_dec_expert_header(mut s, &idx, tok, false, '${layer_base}.${tok}.safetensors')!
		}
		part := exlr8_expert_decode_unit_opt(&idx, &block, &th, &sh, ref.e, ref.proj, u, stream,
			allow_gpu_f16_native)!
		parts << part
	}
	// Canonical unit layout from both native and trellis decode:
	// gate/up parts are (H,128); down parts are (128,H).
	if ref.proj == 2 {
		mut joined := []f32{len: idx.units * 128 * idx.hidden_size}
		for u in 0 .. idx.units {
			for i in 0 .. 128 * idx.hidden_size {
				joined[u * 128 * idx.hidden_size + i] = parts[u][i]
			}
		}
		return exlr8_transpose_f32(joined, idx.intermediate_size, idx.hidden_size)!
	}
	mut joined := []f32{len: idx.hidden_size * idx.units * 128}
	for u in 0 .. idx.units {
		for r in 0 .. idx.hidden_size {
			for c in 0 .. 128 {
				joined[r * idx.intermediate_size + u * 128 + c] = parts[u][r * 128 + c]
			}
		}
	}
	return exlr8_transpose_f32(joined, idx.hidden_size, idx.intermediate_size)!
}

// decode_native_expert_gpu_f16 decodes an all-native expert projection (mxfp4 or
// fp8b32 stores) through the CUDA native-unit kernel on stream and returns f16
// bits in the same HF orientation as decode_expert_projection. If any unit in
// the projection is not a native store, is_native is false so model preload
// can fall back to the general decode path.
pub fn (mut s Exlr8DecodeSession) decode_native_expert_gpu_f16(name string, stream cuda.Stream) !Exlr8NativeExpertDecode {
	ref := s.expert_map[name] or { return error('EXLR8: tensor ${name} is not an EXLR8 expert') }
	idx := s.expert_idx[ref.idx_idx]
	pname := exlr8_dec_proj_name(ref.proj)
	tokens := exlr8_dec_expert_tokens(mut s, name, ref, &idx, pname)!
	for tok in tokens {
		if !exlr8_is_native_store(tok) {
			return Exlr8NativeExpertDecode{}
		}
	}
	if !exlr8_gpu_available() {
		return error('EXLR8: GPU native expert decode requested without CUDA')
	}
	vals := s.decode_expert_projection_stream(name, stream)!
	// Raw native bytes were validated against E4M3/E8M0 NaN; GPU f16 dequant
	// legally saturates finite f32 magnitudes > 65504 to f16 +/-Inf.
	exlr8_dec_check_no_nan_f32(vals, name)!
	return Exlr8NativeExpertDecode{
		is_native: true
		f16:       exlr8_dec_to_f16_bits(vals, name)!
	}
}

// decode_f16_bits decodes one manifest tensor to f16 bits in HF/engine
// orientation. Fails closed for f32-manifest entries and unknown tensors.
pub fn (mut s Exlr8DecodeSession) decode_f16_bits(name string) ![]u16 {
	loc := s.manifest.tensor_index[name] or {
		return error('EXLR8: tensor ${name} is not in the loaded manifest')
	}
	if loc.meta.dtype != manifest.exlr8_decoded_f16 {
		return error('EXLR8: tensor ${name} is ${loc.meta.dtype}; use decode_f32 for f32 tensors')
	}
	mut vals := []f32{}
	mut has_gpu_native := false
	if name in s.expert_map {
		ref := s.expert_map[name]
		idx := s.expert_idx[ref.idx_idx]
		pname := exlr8_dec_proj_name(ref.proj)
		if exlr8_gpu_available() {
			tokens := exlr8_dec_expert_tokens(mut s, name, ref, &idx, pname)!
			for tok in tokens {
				if exlr8_is_native_store(tok) {
					has_gpu_native = true
					break
				}
			}
		}
		vals = s.decode_expert_projection(name)!
	} else if ref := s.dense_map[name] {
		if ref.is_vector {
			vals = exlr8_dec_vector_f32(mut s, ref, name)!
		} else {
			s.exlr8_dec_ensure_dense_verified(ref)!
			df := s.dense_files[ref.file_idx]
			m := s.dense_sel[name] or { return error('EXLR8: matrix ${name} absent') }
			ovmap := if ref.file_idx >= 0 && ref.file_idx < s.dense_overlays.len {
				s.dense_overlays[ref.file_idx]
			} else {
				map[string][]u8{}
			}
			if ovmap.len == 0 {
				vals = exlr8_dense_decode(&df, &m)!
			} else {
				vals = exlr8_dense_decode_overlay(&df, &m, ovmap)!
			}
		}
	} else {
		return error('EXLR8: no decode source for ${name}')
	}
	if has_gpu_native {
		exlr8_dec_check_no_nan_f32(vals, name)!
	} else {
		exlr8_dec_check_f32(vals, name)!
	}
	want := int(loc.meta.length / 2)
	if vals.len != want {
		return error('EXLR8: decoded ${name} has ${vals.len} values, manifest expects ${want}')
	}
	return exlr8_dec_to_f16_bits(vals, name)
}

// decode_f32 decodes one manifest tensor to f32 (HF/engine orientation).
pub fn (mut s Exlr8DecodeSession) decode_f32(name string) ![]f32 {
	loc := s.manifest.tensor_index[name] or {
		return error('EXLR8: tensor ${name} is not in the loaded manifest')
	}
	mut vals := []f32{}
	if name in s.expert_map {
		vals = s.decode_expert_projection_opt(name, cuda.Stream(unsafe { nil }), false)!
	} else if ref := s.dense_map[name] {
		if ref.is_vector {
			vals = exlr8_dec_vector_f32(mut s, ref, name)!
		} else {
			s.exlr8_dec_ensure_dense_verified(ref)!
			df := s.dense_files[ref.file_idx]
			m := s.dense_sel[name] or { return error('EXLR8: matrix ${name} absent') }
			ovmap := if ref.file_idx >= 0 && ref.file_idx < s.dense_overlays.len {
				s.dense_overlays[ref.file_idx]
			} else {
				map[string][]u8{}
			}
			if ovmap.len == 0 {
				vals = exlr8_dense_decode(&df, &m)!
			} else {
				vals = exlr8_dense_decode_overlay(&df, &m, ovmap)!
			}
		}
	} else {
		return error('EXLR8: no decode source for ${name}')
	}
	exlr8_dec_check_f32(vals, name)!
	mut elems := int(loc.meta.length / 4)
	if loc.meta.dtype == manifest.exlr8_decoded_f16 {
		elems = int(loc.meta.length / 2)
	}
	if vals.len != elems {
		return error('EXLR8: decoded ${name} has ${vals.len} values, manifest expects ${elems}')
	}
	return vals
}

// exlr8_validate_drafter_pair validates both dirs as EXLR8 releases, requires
// compatible hidden size/vocab, and verifies dense/expert index hash sidecars.
pub fn exlr8_validate_drafter_pair(target_dir string, drafter_dir string) ! {
	if !exlr8_dir_is_release(target_dir) {
		return error('EXLR8: target dir is not a valid EXLR8 release: ${target_dir}')
	}
	if !exlr8_dir_is_release(drafter_dir) {
		return error('EXLR8: drafter dir is not a valid EXLR8 release: ${drafter_dir}')
	}
	trel := exlr8_release_discover(target_dir)!
	drel := exlr8_release_discover(drafter_dir)!
	tn := exlr8_manifest_default_name(target_dir)!
	dn := exlr8_manifest_default_name(drafter_dir)!
	tm := exlr8_manifest_load(target_dir, tn)!
	dm := exlr8_manifest_load(drafter_dir, dn)!
	exlr8_manifest_validate_requires(&tm)!
	exlr8_manifest_validate_requires(&dm)!
	tcfg := manifest.load_model_config(target_dir)!
	dcfg := manifest.load_model_config(drafter_dir)!
	if tcfg.hidden_size != dcfg.hidden_size {
		return error('EXLR8 drafter pair: hidden_size ${tcfg.hidden_size} != ${dcfg.hidden_size}')
	}
	if tcfg.vocab_size != dcfg.vocab_size {
		return error('EXLR8 drafter pair: vocab_size ${tcfg.vocab_size} != ${dcfg.vocab_size}')
	}
	exlr8_dec_verify_release_hashes(target_dir, &trel)!
	exlr8_dec_verify_release_hashes(drafter_dir, &drel)!
}

fn exlr8_dec_rel_to_root(root string, path string) !string {
	rr := os.real_path(root).replace('\\', '/')
	rp := os.real_path(path).replace('\\', '/')
	prefix := if rr.ends_with('/') { rr } else { rr + '/' }
	if !rp.starts_with(prefix) {
		return error('EXLR8: ${path} is outside release root ${root}')
	}
	return rp[prefix.len..]
}

fn exlr8_dec_verify_release_hashes(root string, rel &Exlr8Release) ! {
	mut paths := []string{}
	for f in rel.dense_files {
		paths << exlr8_dec_rel_to_root(root, f.path)!
	}
	for ip in rel.expert_index_files {
		paths << exlr8_dec_rel_to_root(root, ip)!
	}
	for tp in rel.expert_trellis_files {
		paths << exlr8_dec_rel_to_root(root, tp)!
	}
	for sp in rel.expert_store_files {
		paths << exlr8_dec_rel_to_root(root, sp)!
	}
	for mp in rel.manifest_json {
		paths << exlr8_dec_rel_to_root(root, mp)!
	}
	for mp in rel.manifest_safetensors {
		paths << exlr8_dec_rel_to_root(root, mp)!
	}
	for sp in rel.index_slice_files {
		paths << 'index-slices/${sp}'
	}
	paths.sort()
	for p in paths {
		exlr8_release_verify_hash(root, p)!
	}
}
