module exlr8

// EXLR8 dense/vocab/extra/split files: safetensors header + `matrices`
// metadata validation, format/scheme/version detection (exlr8-v2/v4,
// exlr8-trellis-v4/native-v4), matrix records, dense checksum verification
// (xxhash64) and dense decode via exlr8_core_codec. Fail-closed on unknown
// formats, bad metadata, shape/dtype mismatches, NaN encodings and checksum
// mismatches.

import encoding.binary
import json2
import loader.fitq
import loader.manifest
import math
import os

pub struct Exlr8DenseMatrix {
pub:
	stored_name     string // key: M or M.kK group name
	base            string // actual tensor base (M or M.kK)
	format          Exlr8DenseFormat
	format_text     string
	side            string // replicated / out / in
	unit            int
	rotation        string // own or a named rotation
	solve           string // copy / rtn / hessian
	codebook        string
	width_token     string // '' for single-width, kK for multi-width
	record          []i64
	data            map[string]string // data suffix -> tensor name
	owned           []string
	checksum_tensor string
	record_tensor   string
}

pub struct Exlr8DenseFile {
pub:
	path           string
	header         manifest.SafetensorsFile
	format_version string // exlr8-v2 or exlr8-v4
	scheme         string
	layer          int
	has_layer      bool
	hf_prefix      string
	tensor_prefix  string
	model_profile  string
	group          string
	contents       string
	matrices       map[string]Exlr8DenseMatrix // single-width group name -> matrix
	matrix_groups  map[string][]string // group -> base names
	owned          map[string]bool
	vectors        []string
}

fn exlr8_dense_data_suffixes(kind Exlr8DenseKind) []string {
	return match kind {
		.trellis { ['trellis', 'suh', 'svh'] }
		.int4_g32 { ['q4', 's4'] }
		.int8_g { ['q8', 's8'] }
		.mxfp8 { ['fp8', 'e8m0'] }
		.fp8_b128 { ['fp8', 'scale'] }
		.fp8_b32 { ['fp8', 'e8m0'] }
		.fp8_row { ['fp8', 'scale'] }
		.bf16 { ['bf16'] }
		.fp32 { ['fp32'] }
		.row_trellis { ['rows', 'svh', 'suh'] }
	}
}

fn exlr8_dense_is_code(kind Exlr8DenseKind) bool {
	return kind == .trellis || kind == .row_trellis
}

fn exlr8_dense_json_obj(v json2.Any, ctx string) !map[string]json2.Any {
	match v {
		map[string]json2.Any { return v }
		else { return error('EXLR8 ${ctx}: expected JSON object') }
	}
}

fn exlr8_dense_json_str(v json2.Any, ctx string) !string {
	match v {
		string { return v }
		else { return error('EXLR8 ${ctx}: expected string') }
	}
}

fn exlr8_dense_json_u64(v json2.Any, ctx string) !u64 {
	match v {
		i8 { if v < 0 { return error('EXLR8 ${ctx}: expected non-negative integer') } return u64(v) }
		i16 { if v < 0 { return error('EXLR8 ${ctx}: expected non-negative integer') } return u64(v) }
		int { if v < 0 { return error('EXLR8 ${ctx}: expected non-negative integer') } return u64(v) }
		i64 { if v < 0 { return error('EXLR8 ${ctx}: expected non-negative integer') } return u64(v) }
		u8 { return u64(v) }
		u16 { return u64(v) }
		u32 { return u64(v) }
		u64 { return v }
		f32 {
			if math.is_nan(v) || math.is_inf(v, 0) || v < 0 || math.floor(f64(v)) != f64(v) {
				return error('EXLR8 ${ctx}: expected non-negative integer')
			}
			return u64(v)
		}
		f64 {
			if math.is_nan(v) || math.is_inf(v, 0) || v < 0 || math.floor(v) != v {
				return error('EXLR8 ${ctx}: expected non-negative integer')
			}
			return u64(v)
		}
		else { return error('EXLR8 ${ctx}: expected non-negative integer') }
	}
}

fn exlr8_tensor_dtype_size(dtype string) !u64 {
	return match dtype {
		'U8', 'I8', 'F8_E4M3', 'F8_E8M0' { u64(1) }
		'F16', 'BF16', 'I16', 'U16' { u64(2) }
		'F32', 'I32', 'U32' { u64(4) }
		'I64', 'U64' { u64(8) }
		else { return error('EXLR8 tensor dtype ${dtype} is not supported') }
	}
}

pub fn exlr8_dense_tensor_elems(meta manifest.TensorMeta) !u64 {
	mut n := u64(1)
	for d in meta.shape {
		if d < 0 {
			return error('EXLR8: negative tensor dimension ${d}')
		}
		ud := u64(d)
		if ud != 0 && n > ~u64(0) / ud {
			return error('EXLR8: tensor element count overflows u64')
		}
		n *= ud
	}
	return n
}

fn exlr8_dense_checked_nbytes(meta manifest.TensorMeta) !u64 {
	elems := exlr8_dense_tensor_elems(meta)!
	dsize := exlr8_tensor_dtype_size(meta.dtype)!
	if dsize != 0 && elems > ~u64(0) / dsize {
		return error('EXLR8: tensor byte size overflows u64')
	}
	return elems * dsize
}

fn exlr8_read_file_range(path string, off u64, len u64) ![]u8 {
	if len > u64(0x7fffffff) {
		return error('EXLR8 read of ${len} bytes from ${path} exceeds 2 GiB cap')
	}
	mut f := os.open(path)!
	defer {
		f.close()
	}
	raw := f.read_bytes_at(int(len), off)
	if u64(raw.len) != len {
		return error('EXLR8 short read from ${path} at ${off}: ${raw.len}/${len}')
	}
	return raw
}

// exlr8_read_tensor_bytes reads a whole tensor's bytes.
pub fn exlr8_read_tensor_bytes(header &manifest.SafetensorsFile, name string) ![]u8 {
	if name !in header.tensors {
		return error('EXLR8 ${header.path}: missing tensor ${name}')
	}
	meta := header.tensors[name]
	if meta.offset > ~u64(0) - header.data_offset {
		return error('EXLR8 ${header.path}: tensor ${name} offset overflows u64')
	}
	expected_bytes := exlr8_dense_checked_nbytes(meta)!
	raw := exlr8_read_file_range(header.path, header.data_offset + meta.offset, meta.length)!
	if u64(raw.len) != expected_bytes {
		return error('EXLR8 ${header.path}: tensor ${name} byte length mismatch')
	}
	return raw
}

fn exlr8_read_u64_vec(header &manifest.SafetensorsFile, name string) ![]u64 {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
	if meta.dtype != 'U64' && meta.dtype != 'I64' {
		return error('EXLR8 ${header.path}: tensor ${name} dtype ${meta.dtype} is not integer 64')
	}
	raw := exlr8_read_tensor_bytes(header, name)!
	mut out := []u64{cap: raw.len / 8}
	for i in 0 .. raw.len / 8 {
		out << binary.little_endian_u64(raw[i * 8..i * 8 + 8])
	}
	return out
}

fn exlr8_read_i64_vec(header &manifest.SafetensorsFile, name string) ![]i64 {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
	if meta.dtype != 'I64' {
		return error('EXLR8 ${header.path}: tensor ${name} dtype ${meta.dtype} is not I64')
	}
	raw := exlr8_read_tensor_bytes(header, name)!
	mut out := []i64{cap: raw.len / 8}
	for i in 0 .. raw.len / 8 {
		out << i64(binary.little_endian_u64(raw[i * 8..i * 8 + 8]))
	}
	return out
}

fn exlr8_read_f16_vec(header &manifest.SafetensorsFile, name string) ![]f32 {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
	if meta.dtype != 'F16' {
		return error('EXLR8 ${header.path}: tensor ${name} dtype ${meta.dtype} is not F16')
	}
	raw := exlr8_read_tensor_bytes(header, name)!
	mut out := []f32{cap: raw.len / 2}
	for i in 0 .. raw.len / 2 {
		out << fitq.fitq_f16_to_f32(binary.little_endian_u16(raw[i * 2..i * 2 + 2]))
	}
	return out
}

fn exlr8_read_f32_vec(header &manifest.SafetensorsFile, name string) ![]f32 {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
	if meta.dtype != 'F32' {
		return error('EXLR8 ${header.path}: tensor ${name} dtype ${meta.dtype} is not F32')
	}
	raw := exlr8_read_tensor_bytes(header, name)!
	mut out := []f32{cap: raw.len / 4}
	for i in 0 .. raw.len / 4 {
		bits := u32(raw[i * 4]) | (u32(raw[i * 4 + 1]) << 8) | (u32(raw[i * 4 + 2]) << 16)
			| (u32(raw[i * 4 + 3]) << 24)
		out << math.f32_from_bits(bits)
	}
	return out
}

fn exlr8_read_i8_vec(header &manifest.SafetensorsFile, name string) ![]i8 {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
	if meta.dtype != 'I8' {
		return error('EXLR8 ${header.path}: tensor ${name} dtype ${meta.dtype} is not I8')
	}
	raw := exlr8_read_tensor_bytes(header, name)!
	mut out := []i8{cap: raw.len}
	for b in raw {
		out << i8(b)
	}
	return out
}

fn exlr8_dense_overlay_bytes(header &manifest.SafetensorsFile, name string, overlays map[string][]u8) ![]u8 {
	if name in overlays {
		ov := overlays[name]
		meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
		expected_bytes := exlr8_dense_checked_nbytes(meta)!
		if u64(ov.len) != expected_bytes {
			return error('EXLR8 ${header.path}: overlay tensor ${name} byte length mismatch')
		}
		return ov
	}
	return exlr8_read_tensor_bytes(header, name)
}

fn exlr8_dense_overlay_f16_vec(header &manifest.SafetensorsFile, name string, overlays map[string][]u8) ![]f32 {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
	if meta.dtype != 'F16' {
		return error('EXLR8 ${header.path}: tensor ${name} dtype ${meta.dtype} is not F16')
	}
	raw := exlr8_dense_overlay_bytes(header, name, overlays)!
	mut out := []f32{cap: raw.len / 2}
	for i in 0 .. raw.len / 2 {
		out << fitq.fitq_f16_to_f32(binary.little_endian_u16(raw[i * 2..i * 2 + 2]))
	}
	return out
}

fn exlr8_dense_overlay_f32_vec(header &manifest.SafetensorsFile, name string, overlays map[string][]u8) ![]f32 {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
	if meta.dtype != 'F32' {
		return error('EXLR8 ${header.path}: tensor ${name} dtype ${meta.dtype} is not F32')
	}
	raw := exlr8_dense_overlay_bytes(header, name, overlays)!
	mut out := []f32{cap: raw.len / 4}
	for i in 0 .. raw.len / 4 {
		bits := u32(raw[i * 4]) | (u32(raw[i * 4 + 1]) << 8) | (u32(raw[i * 4 + 2]) << 16)
			| (u32(raw[i * 4 + 3]) << 24)
		out << math.f32_from_bits(bits)
	}
	return out
}

fn exlr8_dense_overlay_i8_vec(header &manifest.SafetensorsFile, name string, overlays map[string][]u8) ![]i8 {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
	if meta.dtype != 'I8' {
		return error('EXLR8 ${header.path}: tensor ${name} dtype ${meta.dtype} is not I8')
	}
	raw := exlr8_dense_overlay_bytes(header, name, overlays)!
	mut out := []i8{cap: raw.len}
	for b in raw {
		out << i8(b)
	}
	return out
}

fn exlr8_dense_parse_codebooks_meta(text string) !map[string]string {
	mut out := map[string]string{}
	if text.trim_space().len == 0 {
		return out
	}
	for raw in text.split(';') {
		entry := raw.trim_space()
		if entry.len == 0 {
			continue
		}
		names := exlr8_parse_codebook_list(entry)!
		name := names[0]
		if name in out {
			return error('EXLR8 codebooks metadata lists ${name} twice')
		}
		out[name] = entry
	}
	return out
}

fn exlr8_dense_tensor_shape_eq(meta manifest.TensorMeta, expect []i64) bool {
	if meta.shape.len != expect.len {
		return false
	}
	for i in 0 .. expect.len {
		if meta.shape[i] != expect[i] {
			return false
		}
	}
	return true
}

fn exlr8_dense_require_tensor(header &manifest.SafetensorsFile, name string, dtype string, shape []i64) ! {
	if name !in header.tensors {
		return error('EXLR8 ${header.path}: missing required tensor ${name}')
	}
	meta := header.tensors[name]
	if meta.dtype != dtype {
		return error('EXLR8 ${header.path}: tensor ${name} dtype ${meta.dtype}, expected ${dtype}')
	}
	if !exlr8_dense_tensor_shape_eq(meta, shape) {
		return error('EXLR8 ${header.path}: tensor ${name} shape ${meta.shape}, expected ${shape}')
	}
}

fn exlr8_dense_ceil_div(a int, b int) int {
	return (a + b - 1) / b
}

fn exlr8_dense_validate_matrix(header &manifest.SafetensorsFile, m &Exlr8DenseMatrix, out int, inp int) ! {
	base := m.base
	side := m.side
	fmt := m.format
	k4 := fmt.width_k4
	if exlr8_dense_is_code(fmt.kind) {
		exlr8_check_width(k4, m.codebook)!
		if fmt.kind == .trellis {
			if side == 'in' {
				if inp % 128 != 0 {
					return error('EXLR8 ${base}: trellis side in requires in multiple of 128, got ${inp}')
				}
				entries := inp / 128
				bytes := i64(exlr8_tile_bytes(k4)) * 16 * i64(out) / 32
				exlr8_dense_require_tensor(header, m.data['trellis'], 'U8', [i64(entries), bytes])!
			} else {
				if out % 128 != 0 {
					return error('EXLR8 ${base}: trellis side out requires out multiple of 128, got ${out}')
				}
				entries := out / 128
				bytes := i64(exlr8_tile_bytes(k4)) * 16 * i64(inp) / 32
				exlr8_dense_require_tensor(header, m.data['trellis'], 'U8', [i64(entries), bytes])!
			}
			exlr8_dense_require_tensor(header, m.data['suh'], 'F16', [i64(inp)])!
			exlr8_dense_require_tensor(header, m.data['svh'], 'F16', [i64(out)])!
		} else {
			if side != 'out' || m.unit != 1 {
				return error('EXLR8 ${base}: row-trellis must be side out with unit 1')
			}
			if inp % 256 != 0 {
				return error('EXLR8 ${base}: row-trellis requires in multiple of 256, got ${inp}')
			}
			row_bytes := i64(inp / 256) * i64(exlr8_tile_bytes(k4))
			exlr8_dense_require_tensor(header, m.data['rows'], 'U8', [i64(out), row_bytes])!
			exlr8_dense_require_tensor(header, m.data['suh'], 'F16', [i64(inp)])!
			exlr8_dense_require_tensor(header, m.data['svh'], 'F16', [i64(out)])!
		}
		return
	}
	is_row_major := fmt.kind in [.mxfp8, .fp8_b128, .fp8_row, .bf16, .fp32]
	if side == 'in' && is_row_major {
		return error('EXLR8 ${base}: format ${fmt.text} is row-major and requires side out or replicated, not side in')
	}
	match fmt.kind {
		.int4_g32 {
			if side == 'in' {
				if inp % 128 != 0 {
					return error('EXLR8 ${base}: int4 side in requires in multiple of 128')
				}
				exlr8_dense_require_tensor(header, m.data['q4'], 'U8', [i64(inp / 128), i64(out), 64])!
				exlr8_dense_require_tensor(header, m.data['s4'], 'F16', [i64(inp / 128), i64(out), 4])!
			} else {
				if inp % 32 != 0 {
					return error('EXLR8 ${base}: int4 requires in multiple of 32')
				}
				exlr8_dense_require_tensor(header, m.data['q4'], 'U8', [i64(out), i64(inp / 2)])!
				exlr8_dense_require_tensor(header, m.data['s4'], 'F16', [i64(out), i64(inp / 32)])!
			}
		}
		.int8_g {
			g := fmt.group
			if g !in [16, 32, 64, 128] || inp % g != 0 {
				return error('EXLR8 ${base}: int8 group size ${g} invalid for in ${inp}')
			}
			if side == 'in' {
				if inp % 128 != 0 {
					return error('EXLR8 ${base}: int8 side in requires in multiple of 128')
				}
				exlr8_dense_require_tensor(header, m.data['q8'], 'I8', [i64(inp / 128), i64(out), 128])!
				exlr8_dense_require_tensor(header, m.data['s8'], 'F16', [i64(inp / 128), i64(out), 128 / g])!
			} else {
				exlr8_dense_require_tensor(header, m.data['q8'], 'I8', [i64(out), i64(inp)])!
				exlr8_dense_require_tensor(header, m.data['s8'], 'F16', [i64(out), i64(inp / g)])!
			}
		}
		.mxfp8 {
			if inp % 32 != 0 {
				return error('EXLR8 ${base}: mxfp8 requires in multiple of 32')
			}
			exlr8_dense_require_tensor(header, m.data['fp8'], 'U8', [i64(out), i64(inp)])!
			exlr8_dense_require_tensor(header, m.data['e8m0'], 'U8', [i64(out), i64(inp / 32)])!
		}
		.fp8_b128 {
			exlr8_dense_require_tensor(header, m.data['fp8'], 'U8', [i64(out), i64(inp)])!
			exlr8_dense_require_tensor(header, m.data['scale'], 'F32', [
				i64(exlr8_dense_ceil_div(out, 128)),
				i64(exlr8_dense_ceil_div(inp, 128)),
			])!
		}
		.fp8_b32 {
			if side == 'in' {
				if inp % 128 != 0 {
					return error('EXLR8 ${base}: fp8 b32 side in requires in multiple of 128')
				}
				exlr8_dense_require_tensor(header, m.data['fp8'], 'U8', [i64(inp / 128), i64(out), 128])!
				exlr8_dense_require_tensor(header, m.data['e8m0'], 'U8', [
					i64(inp / 128),
					i64(exlr8_dense_ceil_div(out, 32)),
					4,
				])!
			} else {
				exlr8_dense_require_tensor(header, m.data['fp8'], 'U8', [i64(out), i64(inp)])!
				exlr8_dense_require_tensor(header, m.data['e8m0'], 'U8', [
					i64(exlr8_dense_ceil_div(out, 32)),
					i64(exlr8_dense_ceil_div(inp, 32)),
				])!
			}
		}
		.fp8_row {
			exlr8_dense_require_tensor(header, m.data['fp8'], 'U8', [i64(out), i64(inp)])!
			exlr8_dense_require_tensor(header, m.data['scale'], 'F32', [i64(out)])!
		}
		.bf16 {
			exlr8_dense_require_tensor(header, m.data['bf16'], 'BF16', [i64(out), i64(inp)])!
		}
		.fp32 {
			exlr8_dense_require_tensor(header, m.data['fp32'], 'F32', [i64(out), i64(inp)])!
		}
		else {}
	}
}

fn exlr8_dense_record(header &manifest.SafetensorsFile, base string, matrices_text string, rot_names []string) !( []i64, Exlr8DenseFormat, string, int, string, string ) {
	rec_tensor := '${base}.record'
	if rec_tensor !in header.tensors {
		return error('EXLR8 ${header.path}: matrix ${base} missing ${rec_tensor}')
	}
	rec := exlr8_read_i64_vec(header, rec_tensor)!
	if rec.len != 8 {
		return error('EXLR8 ${header.path}: ${rec_tensor} has ${rec.len} fields, expected 8')
	}
	if rec[1] <= 0 || rec[2] <= 0 || rec[1] > i64(0x7fffffff) || rec[2] > i64(0x7fffffff) {
		return error('EXLR8 ${header.path}: ${base} record shape (${rec[1]}, ${rec[2]}) out of range')
	}
	if matrices_text.len == 0 {
		if rec[0] < 1 || rec[0] > 9 {
			return error('EXLR8 ${header.path}: ${base} has legacy format ${rec[0]} and the file has no matrices metadata')
		}
		kind := exlr8_dense_kind_from_legacy(int(rec[0]))!
		mut fmt := Exlr8DenseFormat{}
		if exlr8_dense_is_code(kind) {
			k4 := exlr8_legacy_width_to_k4(rec[3])!
			if k4 <= 0 {
				return error('EXLR8 ${header.path}: ${base} legacy width ${rec[3]} is invalid')
			}
			mut text := ''
			match kind {
				.trellis { text = 'trellis ${exlr8_width_name(k4)}' }
				.row_trellis { text = 'row-trellis ${exlr8_width_name(k4)}' }
				else {}
			}
			fmt = exlr8_parse_dense_format(text)!
		} else {
			text := match kind {
				.int4_g32 { 'int4 g32' }
				.mxfp8 { 'mxfp8' }
				.fp8_b128 { 'fp8 b128' }
				.fp8_b32 { 'fp8 b32' }
				.fp8_row { 'fp8 row' }
				.bf16 { 'bf16' }
				.fp32 { 'fp32' }
				else { return error('EXLR8 ${header.path}: unsupported legacy dense kind') }
			}
			fmt = exlr8_parse_dense_format(text)!
		}
		side := match rec[4] {
			0 { 'replicated' }
			1 { 'out' }
			2 { 'in' }
			else { return error('EXLR8 ${header.path}: ${base} record side ${rec[4]} invalid') }
		}
		unit := int(rec[5])
		if side == 'replicated' && unit != 0 {
			return error('EXLR8 ${header.path}: ${base} replicated matrix has unit ${unit}')
		}
		if side != 'replicated' && unit < 1 {
			return error('EXLR8 ${header.path}: ${base} sharded matrix has unit ${unit}')
		}
		mut rotation := 'own'
		if rec[6] != 0 {
			idx := int(rec[6])
			if idx < 1 || idx > rot_names.len {
				return error('EXLR8 ${header.path}: ${base} record rotation ${rec[6]} has no name')
			}
			rotation = rot_names[idx - 1]
		}
		if rec[7] != 0 && rec[7] != 1 {
			return error('EXLR8 ${header.path}: ${base} record solve ${rec[7]} invalid')
		}
		solve := if rec[7] == 0 { 'rtn' } else { 'hessian' }
		return rec, fmt, side, unit, rotation, solve
	}
	raw_matrices := json2.decode[json2.Any](matrices_text) or {
		return error('EXLR8 ${header.path}: matrices metadata is not valid JSON: ${err}')
	}
	desc_obj := exlr8_dense_json_obj(raw_matrices, '${header.path}: matrices')!
	if base !in desc_obj {
		return error('EXLR8 ${header.path}: matrices metadata does not describe ${base}')
	}
	obj_base := desc_obj[base] or { return error('EXLR8 ${header.path}: matrices metadata does not describe ${base}') }
	d := exlr8_dense_json_obj(obj_base, '${header.path}: matrices[${base}]')!
	for k, _ in d {
		if k !in ['format', 'side', 'unit', 'rotation', 'solve'] {
			return error('EXLR8 ${header.path}: matrices[${base}]: unknown key ${k}')
		}
	}
	for req in ['format', 'side', 'solve'] {
		if req !in d {
			return error('EXLR8 ${header.path}: matrices[${base}]: missing ${req}')
		}
	}
	fmt := exlr8_parse_dense_format(exlr8_dense_json_str(d['format'] or { return error('EXLR8 ${header.path}: matrices[${base}]: missing format') }, 'matrices[${base}].format')!)!
	side_text := exlr8_dense_json_str(d['side'] or { return error('EXLR8 ${header.path}: matrices[${base}]: missing side') }, 'matrices[${base}].side')!
	side_enum := exlr8_parse_side(side_text) or {
		return error('EXLR8 ${header.path}: matrices[${base}].side ${side_text} invalid')
	}
	side := match side_enum {
		.replicated { 'replicated' }
		.output { 'out' }
		.input { 'in' }
	}
	solve_text := exlr8_dense_json_str(d['solve'] or { return error('EXLR8 ${header.path}: matrices[${base}]: missing solve') }, 'matrices[${base}].solve')!
	solve_enum := exlr8_parse_solve(solve_text) or {
		return error('EXLR8 ${header.path}: matrices[${base}].solve ${solve_text} invalid')
	}
	solve := match solve_enum {
		.rtn { solve_text }
		.hessian { 'hessian' }
	}
	mut unit := 0
	if side == 'replicated' {
		if 'unit' in d {
			return error('EXLR8 ${header.path}: matrices[${base}]: replicated matrix must omit unit')
		}
	} else {
		if 'unit' !in d {
			return error('EXLR8 ${header.path}: matrices[${base}]: sharded matrix requires unit')
		}
		u := exlr8_dense_json_u64(d['unit'] or { return error('EXLR8 ${header.path}: matrices[${base}]: missing unit') }, 'matrices[${base}].unit')!
		if u < 1 || u > u64(0x7fffffff) {
			return error('EXLR8 ${header.path}: matrices[${base}].unit ${u} invalid')
		}
		unit = int(u)
	}
	mut rotation := 'own'
	if 'rotation' in d {
		if !exlr8_dense_is_code(fmt.kind) {
			return error('EXLR8 ${header.path}: matrices[${base}]: rotation is only valid for trellis/row-trellis')
		}
		rotation = exlr8_dense_json_str(d['rotation'] or { return error('EXLR8 ${header.path}: matrices[${base}]: missing rotation') }, 'matrices[${base}].rotation')!
		if rotation != 'own' && rotation !in rot_names {
			return error('EXLR8 ${header.path}: matrices[${base}]: rotation ${rotation} not in metadata rotations')
		}
	}
	side_code := exlr8_side_code(side_enum)
	lw := if exlr8_dense_is_code(fmt.kind) { exlr8_legacy_width(fmt.width_k4) } else { i64(0) }
	mut rot_code := 0
	if rotation != 'own' {
		rot_code = rot_names.index(rotation) + 1
	}
	solve_code := exlr8_solve_code(solve_enum)
	kind_code := exlr8_dense_legacy_code(fmt.kind)
	wants := [i64(kind_code), 0, 0, lw, i64(side_code), i64(unit), i64(rot_code), i64(solve_code)]
	for idx in [0, 3, 4, 5, 6, 7] {
		if rec[idx] != 0 && rec[idx] != wants[idx] {
			return error('EXLR8 ${header.path}: ${base} record field ${idx} is ${rec[idx]}, description expects ${wants[idx]}')
		}
	}
	mut rec2 := rec.clone()
	rec2[0] = i64(kind_code)
	rec2[3] = lw
	rec2[4] = i64(side_code)
	rec2[5] = i64(unit)
	rec2[7] = i64(solve_code)
	return rec2, fmt, side, unit, rotation, solve
}

fn exlr8_dense_parse_rotations(header &manifest.SafetensorsFile) ![]string {
	if 'rotations' in header.metadata {
		mut rn := []string{}
		for part in header.metadata['rotations'].split(',') {
			t := part.trim_space()
			if t.len > 0 {
				rn << t
			}
		}
		if rn.len == 0 {
			return error('EXLR8 ${header.path}: rotations metadata is empty')
		}
		return rn
	}
	return ['attn_in', 'q_resid', 'mlp_in']
}

fn exlr8_dense_matrix_from_base(header &manifest.SafetensorsFile, names []string, base string, matrices_text string, rot_names []string) !Exlr8DenseMatrix {
	rec, fmt, side, unit, rotation, solve := exlr8_dense_record(header, base, matrices_text, rot_names)!
	mut cb := 'mcg'
	if exlr8_dense_is_code(fmt.kind) {
		code_prefix := if fmt.kind == .row_trellis { 'rows' } else { 'trellis' }
		mut found := []string{}
		for n in names {
			p := '${base}.${code_prefix}.'
			if n.starts_with(p) {
				found << n[p.len..]
			}
		}
		if found.len > 1 {
			return error('EXLR8 ${header.path}: ${base} names codebooks ${found}')
		}
		if found.len == 1 {
			cb = found[0]
		}
		if cb != 'mcg' {
			if 'codebooks' !in header.metadata {
				return error('EXLR8 ${header.path}: ${base} codebook ${cb} is not listed in codebooks metadata')
			}
			cm := exlr8_dense_parse_codebooks_meta(header.metadata['codebooks'])!
			if cb !in cm {
				return error('EXLR8 ${header.path}: ${base} codebook ${cb} is not listed in codebooks metadata')
			}
			exlr8_check_codebook_text(cb, cm[cb])!
		}
		exlr8_check_width(fmt.width_k4, cb)!
	}
	mut data := map[string]string{}
	mut owned_list := []string{cap: 4}
	owned_list << '${base}.record'
	owned_list << '${base}.checksum'
	for s in exlr8_dense_data_suffixes(fmt.kind) {
		mut tname := '${base}.${s}'
		if exlr8_dense_is_code(fmt.kind) && s == if fmt.kind == .row_trellis { 'rows' } else { 'trellis' } {
			if cb != 'mcg' {
				tname = '${base}.${s}.${cb}'
			}
		}
		data[s] = tname
		owned_list << tname
	}
	mut stored := base
	mut width_token := ''
	last := base.last_index('.') or { -1 }
	if last > 0 {
		w := base[last + 1..]
		if k4 := exlr8_name_width(w) {
			if k4 > 0 {
				stored = base[..last]
				width_token = w
			}
		}
	}
	m := Exlr8DenseMatrix{
		stored_name:     stored
		base:            base
		format:          fmt
		format_text:     fmt.text
		side:            side
		unit:            unit
		rotation:        rotation
		solve:           solve
		codebook:        cb
		width_token:     width_token
		record:          rec
		data:            data
		owned:           owned_list
		checksum_tensor: '${base}.checksum'
		record_tensor:   '${base}.record'
	}
	exlr8_dense_validate_matrix(header, &m, int(rec[1]), int(rec[2]))!
	if m.checksum_tensor !in header.tensors {
		return error('EXLR8 ${header.path}: matrix ${base} missing checksum tensor')
	}
	return m
}

// exlr8_dense_file_load parses a dense/vocab/extra/split safetensors header and
// its matrices metadata, validating formats/schemes/versions and matrix records.
pub fn exlr8_dense_file_load(path string) !Exlr8DenseFile {
	header := manifest.open_safetensors_header(path)!
	format_version := exlr8_format_from_metadata(header.metadata)!
	mut scheme := ''
	if format_version == exlr8_format_v4 {
		scheme = exlr8_scheme_from_metadata(header.metadata)!
	}
	mut names := []string{cap: header.tensors.len}
	for k, _ in header.tensors {
		if !k.starts_with('__pad.') {
			names << k
		}
	}
	mut groups := map[string][]string{}
	mut base_group := map[string]string{}
	mut base_width := map[string]string{}
	mut bases := map[string]bool{}
	for n in names {
		if !n.ends_with('.record') {
			continue
		}
		base := n[..n.len - '.record'.len]
		if base.len == 0 {
			return error('EXLR8 ${path}: empty matrix base')
		}
		mut g := base
		mut w := ''
		last := base.last_index('.') or { -1 }
		if last > 0 {
			tail := base[last + 1..]
			if k4 := exlr8_name_width(tail) {
				if k4 > 0 {
					parent := base[..last]
					if '${parent}.record' !in header.tensors {
						g = parent
						w = tail
					}
				}
			}
		}
		groups[g] << base
		base_group[base] = g
		base_width[base] = w
		bases[base] = true
	}
	if bases.len == 0 {
		return error('EXLR8 ${path}: no matrix records found')
	}
	mut matrices_text := ''
	if 'matrices' in header.metadata {
		if format_version == exlr8_format_v2 {
			return error('EXLR8 ${path}: matrices metadata (a v4 feature) in an exlr8-v2 file')
		}
		matrices_text = header.metadata['matrices']
		raw := json2.decode[json2.Any](matrices_text) or {
			return error('EXLR8 ${path}: matrices metadata is not valid JSON: ${err}')
		}
		obj := exlr8_dense_json_obj(raw, '${path}: matrices')!
		for mb, _ in obj {
			if mb !in bases {
				return error('EXLR8 ${path}: matrices describes ${mb}, which the file does not hold')
			}
		}
		for base, _ in bases {
			if base !in obj {
				return error('EXLR8 ${path}: matrices does not describe ${base}')
			}
		}
	}
	rot_names := exlr8_dense_parse_rotations(&header)!
	mut matrices := map[string]Exlr8DenseMatrix{}
	mut by_base := map[string]Exlr8DenseMatrix{}
	for base, _ in bases {
		m := exlr8_dense_matrix_from_base(&header, names, base, matrices_text, rot_names)!
		by_base[base] = m
	}
	// Validate multi-width groups: same shape, side, unit across widths.
	mut owned := map[string]bool{}
	for g, blist in groups {
		mut ref_out := -1
		mut ref_in := -1
		mut ref_side := ''
		mut ref_unit := -1
		for b in blist {
			mm := by_base[b]
			if ref_out < 0 {
				ref_out = int(mm.record[1])
				ref_in = int(mm.record[2])
				ref_side = mm.side
				ref_unit = mm.unit
			} else if int(mm.record[1]) != ref_out || int(mm.record[2]) != ref_in
				|| mm.side != ref_side || mm.unit != ref_unit {
				return error('EXLR8 ${path}: multi-width group ${g} mixes shapes/sides/units')
			}
			for t in mm.owned {
				owned[t] = true
			}
			matrices[b] = mm
		}
		if blist.len == 1 && base_width[blist[0]] == '' {
			// single-width matrix is exposed under its group name
		}
	}
	mut vectors := []string{}
	for n in names {
		if !owned[n] && !n.ends_with('.record') {
			vectors << n
		}
	}
	vectors.sort()
	mut layer := 0
	mut has_layer := false
	if 'layer' in header.metadata {
		lstr := header.metadata['layer'].trim_space()
		if lstr.len == 0 {
			return error('EXLR8 ${path}: layer metadata is empty')
		}
		for i in 0 .. lstr.len {
			if lstr[i] < u8(`0`) || lstr[i] > u8(`9`) {
				return error('EXLR8 ${path}: layer metadata ${lstr} is not a non-negative integer')
			}
		}
		layer = lstr.int()
		has_layer = true
	}
	f := Exlr8DenseFile{
		path:           path
		header:         header
		format_version: format_version
		scheme:         scheme
		layer:          layer
		has_layer:      has_layer
		hf_prefix:      header.metadata['hf_prefix'] or { '' }
		tensor_prefix:  header.metadata['tensor_prefix'] or { '' }
		model_profile:  header.metadata['model_profile'] or { '' }
		group:          header.metadata['group'] or { '' }
		contents:       header.metadata['contents'] or { '' }
		matrices:       matrices
		matrix_groups:  groups
		owned:          owned
		vectors:        vectors
	}
	return f
}

// exlr8_dense_select resolves multi-width dense groups using a manifest's
// per-layer width map (stored matrix name -> width token).
pub fn exlr8_dense_select(f &Exlr8DenseFile, widths map[string]string) !map[string]Exlr8DenseMatrix {
	mut out := map[string]Exlr8DenseMatrix{}
	for g, blist in f.matrix_groups {
		if blist.len == 1 && f.matrices[g].base.len > 0 && f.matrices[g].width_token == '' {
			if g in widths {
				return error('EXLR8 ${f.path}: manifest picks a width for ${g}, which has one width')
			}
			out[g] = f.matrices[g]
			continue
		}
		if g !in widths {
			return error('EXLR8 ${f.path}: ${g} is stored at multiple widths and the manifest picks none')
		}
		tok := widths[g]
		tok_k4 := exlr8_name_width(tok) or {
			return error('EXLR8 ${f.path}: manifest width ${tok} for ${g} is not a kK name: ${err}')
		}
		if tok_k4 <= 0 {
			return error('EXLR8 ${f.path}: manifest width ${tok} for ${g} is not a kK name')
		}
		mut chosen_base := ''
		for b in blist {
			last := b.last_index('.') or { -1 }
			if last > 0 && b[last + 1..] == tok {
				chosen_base = b
				break
			}
		}
		if chosen_base.len == 0 {
			return error('EXLR8 ${f.path}: manifest picks ${tok} for ${g}, not stored')
		}
		out[g] = f.matrices[chosen_base]
	}
	for g, _ in widths {
		if g !in out {
			return error('EXLR8 ${f.path}: manifest picks widths for ${g}, which is not a multi-width matrix')
		}
	}
	return out
}

// ---- checksums ----

fn exlr8_dense_hash_slice(mut h Exlr8Xxh64, header &manifest.SafetensorsFile, name string, elem_start u64, elem_count u64) ! {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name} for checksum') }
	esize := exlr8_tensor_dtype_size(meta.dtype)!
	total := exlr8_dense_tensor_elems(meta)!
	if elem_start > total || elem_count > total - elem_start {
		return error('EXLR8 ${header.path}: checksum range out of bounds for ${name}')
	}
	byte_off := header.data_offset + meta.offset + elem_start * esize
	mut remaining := elem_count * esize
	mut off := byte_off
	mut f := os.open(header.path)!
	defer {
		f.close()
	}
	chunk := u64(4) * 1024 * 1024
	for remaining > 0 {
		take := if remaining > chunk { chunk } else { remaining }
		raw := f.read_bytes_at(int(take), off)
		if u64(raw.len) != take {
			return error('EXLR8 ${header.path}: short read hashing ${name}')
		}
		h.update(raw)
		off += take
		remaining -= take
	}
}

fn exlr8_dense_row_len(header &manifest.SafetensorsFile, name string) !u64 {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
	if meta.shape.len == 0 || meta.shape[0] <= 0 {
		return error('EXLR8 ${header.path}: tensor ${name} has invalid shape for row hashing')
	}
	return exlr8_dense_tensor_elems(meta)! / u64(meta.shape[0])
}

fn exlr8_dense_first_dim(header &manifest.SafetensorsFile, name string) !u64 {
	meta := header.tensors[name] or { return error('EXLR8 ${header.path}: missing tensor ${name}') }
	if meta.shape.len == 0 || meta.shape[0] < 0 {
		return error('EXLR8 ${header.path}: tensor ${name} has invalid first dimension')
	}
	return u64(meta.shape[0])
}

fn exlr8_dense_hash_rows(mut h Exlr8Xxh64, header &manifest.SafetensorsFile, name string, row_start u64, row_count u64) ! {
	row_len := exlr8_dense_row_len(header, name)!
	total_rows := exlr8_dense_first_dim(header, name)!
	if row_start > total_rows || row_count > total_rows - row_start {
		return error('EXLR8 ${header.path}: row range out of bounds for ${name}')
	}
	exlr8_dense_hash_slice(mut h, header, name, row_start * row_len, row_count * row_len)!
}

// exlr8_dense_verify_matrix_checksum recomputes a dense matrix's checksum from
// stored data tensors and compares it with its U64 checksum tensor.
pub fn exlr8_dense_verify_matrix_checksum(f &Exlr8DenseFile, m &Exlr8DenseMatrix) ! {
	header := f.header
	fmt := m.format
	side := m.side
	out := int(m.record[1])
	inp := int(m.record[2])
	sharded := if side == 'in' { inp } else { out }
	n_blocks := exlr8_dense_ceil_div(sharded, 128)
	checksums := exlr8_read_u64_vec(&header, m.checksum_tensor)!
	if checksums.len != n_blocks {
		return error('EXLR8 ${f.path}: ${m.base} checksum count ${checksums.len} != ${n_blocks} blocks')
	}
	if side == 'in' && fmt.kind in [.mxfp8, .fp8_b128, .fp8_row, .bf16, .fp32, .row_trellis] {
		return error('EXLR8 ${f.path}: format ${fmt.text} is row-major and requires side out or replicated')
	}
	for b in 0 .. n_blocks {
		mut h := exlr8_xxh64_new()
		r := u64(128 * b)
		if fmt.kind == .trellis {
			own, other := if side == 'in' { 'suh', 'svh' } else { 'svh', 'suh' }
			trellis_name := m.data['trellis']
			tmeta := header.tensors[trellis_name] or { return error('EXLR8 ${f.path}: missing ${trellis_name}') }
			if tmeta.shape.len != 2 {
				return error('EXLR8 ${f.path}: trellis tensor ${trellis_name} is not 2-D')
			}
			entry_elems := u64(tmeta.shape[1])
			exlr8_dense_hash_slice(mut h, &header, trellis_name, u64(b) * entry_elems, entry_elems)!
			exlr8_dense_hash_slice(mut h, &header, m.data[own], r, 128)!
			exlr8_dense_hash_slice(mut h, &header, m.data[other], 0, u64(if other == 'suh' { inp } else { out }))!
		} else if fmt.kind == .row_trellis {
			rows_left := if out - int(r) < 128 { out - int(r) } else { 128 }
			exlr8_dense_hash_rows(mut h, &header, m.data['rows'], r, u64(rows_left))!
			exlr8_dense_hash_slice(mut h, &header, m.data['svh'], r, u64(rows_left))!
			exlr8_dense_hash_slice(mut h, &header, m.data['suh'], 0, u64(inp))!
		} else if fmt.kind in [.int4_g32, .fp8_b32, .int8_g] && side == 'in' {
			for s in exlr8_dense_data_suffixes(fmt.kind) {
				tname := m.data[s]
				tna := header.tensors[tname] or { return error('EXLR8 missing tensor ${tname}') }
				mut total := exlr8_dense_tensor_elems(tna)!
				entries := exlr8_dense_first_dim(&header, tname)!
				if entries == 0 {
					return error('EXLR8 ${f.path}: ${tname} has zero entries')
				}
				exlr8_dense_hash_slice(mut h, &header, tname, u64(b) * (total / entries), total / entries)!
			}
		} else if fmt.kind == .fp8_b32 {
			rows_left := if out - int(r) < 128 { out - int(r) } else { 128 }
			exlr8_dense_hash_rows(mut h, &header, m.data['fp8'], r, u64(rows_left))!
			e_name := m.data['e8m0']
			total_rows := exlr8_dense_first_dim(&header, e_name)!
			row_len := exlr8_dense_row_len(&header, e_name)!
			start_row := u64(4 * b)
			cnt := if total_rows - start_row < 4 { total_rows - start_row } else { 4 }
			exlr8_dense_hash_slice(mut h, &header, e_name, start_row * row_len, cnt * row_len)!
		} else if fmt.kind == .fp8_b128 {
			rows_left := if out - int(r) < 128 { out - int(r) } else { 128 }
			exlr8_dense_hash_rows(mut h, &header, m.data['fp8'], r, u64(rows_left))!
			s_name := m.data['scale']
			row_len := exlr8_dense_row_len(&header, s_name)!
			exlr8_dense_hash_slice(mut h, &header, s_name, u64(b) * row_len, row_len)!
		} else {
			rows_left := if out - int(r) < 128 { out - int(r) } else { 128 }
			for s in exlr8_dense_data_suffixes(fmt.kind) {
				exlr8_dense_hash_rows(mut h, &header, m.data[s], r, u64(rows_left))!
			}
		}
		got := h.digest()
		if got != checksums[b] {
			return error('EXLR8 ${f.path}: ${m.base} checksum block ${b} mismatch: ${got:x} != ${checksums[b]:x}')
		}
	}
}

// exlr8_dense_file_verify_checksums verifies every matrix in the file.
pub fn exlr8_dense_file_verify_checksums(f &Exlr8DenseFile) ! {
	for _, m in f.matrices {
		exlr8_dense_verify_matrix_checksum(f, &m)!
	}
}

// ---- decode ----

fn exlr8_dense_e4m3(b u8) !f32 {
	if (b & 0x7f) == 0x7f {
		return error('EXLR8 dense fp8 byte 0x${b:02x} is NaN')
	}
	return exlr8_e4m3_bits_to_f32(b)
}

fn exlr8_dense_e8m0(b u8) !f32 {
	if b == 0xff {
		return error('EXLR8 dense E8M0 scale byte 0xFF is NaN')
	}
	return exlr8_e8m0_to_f32(b)
}

// exlr8_dense_decode decodes one dense matrix to fp32 HF orientation (out, in).
pub fn exlr8_dense_decode(f &Exlr8DenseFile, m &Exlr8DenseMatrix) ![]f32 {
	return exlr8_dense_decode_impl(f, m, map[string][]u8{})
}

// exlr8_dense_decode_overlay decodes one dense matrix with qheal overlay
// tensors substituted in memory (base checksums are verified separately on the
// unmodified file before this decode).
fn exlr8_dense_decode_overlay(f &Exlr8DenseFile, m &Exlr8DenseMatrix, overlays map[string][]u8) ![]f32 {
	return exlr8_dense_decode_impl(f, m, overlays)
}

fn exlr8_dense_decode_impl(f &Exlr8DenseFile, m &Exlr8DenseMatrix, overlays map[string][]u8) ![]f32 {
	header := f.header
	fmt := m.format
	side := m.side
	if m.record.len < 3 || m.record[1] <= 0 || m.record[2] <= 0
		|| m.record[1] > i64(0x7fffffff) || m.record[2] > i64(0x7fffffff) {
		return error('EXLR8 ${f.path}: ${m.base} record shape out of range')
	}
	out := int(m.record[1])
	inp := int(m.record[2])
	total_u64 := u64(out) * u64(inp)
	if total_u64 == 0 || total_u64 > u64(0x7fffffff) {
		return error('EXLR8 ${f.path}: ${m.base} matrix element count ${out}x${inp} exceeds INT_MAX')
	}
	total_elems := int(total_u64)
	if fmt.kind == .trellis {
		cb := exlr8_codebook_from_name(m.codebook)!
		k4 := fmt.width_k4
		raw := exlr8_read_tensor_bytes(&header, m.data['trellis'])!
		entry_bytes_u64 := u64(exlr8_tile_bytes(k4)) * u64(if side == 'in' { out } else { inp }) / 2
		if entry_bytes_u64 == 0 || entry_bytes_u64 > u64(0x7fffffff) || u64(raw.len) % entry_bytes_u64 != 0 {
			return error('EXLR8 ${f.path}: ${m.base} trellis bytes do not divide into entries')
		}
		entry_bytes := int(entry_bytes_u64)
		entries := raw.len / entry_bytes
		mut t := []f32{len: total_elems}
		if side == 'in' {
			for g in 0 .. entries {
				part := if exlr8_gpu_available() { exlr8_gpu_tiles_in_major(raw[g * entry_bytes..(g + 1) * entry_bytes], k4, out, cb)! } else { exlr8_tiles_in_major(raw[g * entry_bytes..(g + 1) * entry_bytes], k4, out, cb)! }
				for i in 0 .. 128 * out {
					t[g * 128 * out + i] = part[i]
				}
			}
		} else {
			for g in 0 .. entries {
				part := exlr8_tiles_out_major(raw[g * entry_bytes..(g + 1) * entry_bytes], k4, inp,
					128, cb)!
				for r in 0 .. inp {
					for c in 0 .. 128 {
						t[r * out + g * 128 + c] = part[r * 128 + c]
					}
				}
			}
		}
		suh := exlr8_dense_overlay_f16_vec(&header, m.data['suh'], overlays)!
		svh := exlr8_dense_overlay_f16_vec(&header, m.data['svh'], overlays)!
		w := exlr8_reconstruct_f32(t, inp, out, suh, svh)!
		return exlr8_transpose_f32(w, inp, out)!
	}
	if fmt.kind == .row_trellis {
		cb := exlr8_codebook_from_name(m.codebook)!
		k4 := fmt.width_k4
		rows_raw := exlr8_read_tensor_bytes(&header, m.data['rows'])!
		row_bytes_u64 := u64(inp / 256) * u64(exlr8_tile_bytes(k4))
		if row_bytes_u64 == 0 || row_bytes_u64 > u64(0x7fffffff) || u64(out) * row_bytes_u64 != u64(rows_raw.len) {
			return error('EXLR8 ${f.path}: ${m.base} row-trellis byte length mismatch')
		}
		row_bytes := int(row_bytes_u64)
		suh := exlr8_dense_overlay_f16_vec(&header, m.data['suh'], overlays)!
		svh := exlr8_dense_overlay_f16_vec(&header, m.data['svh'], overlays)!
		mut hf := []f32{len: total_elems}
		mut vec := []f32{len: 128}
		for r in 0 .. out {
			mut vals := exlr8_decode_tiles_stream(rows_raw[r * row_bytes..(r + 1) * row_bytes], k4, cb)!
			if vals.len != inp {
				return error('EXLR8 ${f.path}: ${m.base} row ${r} decoded ${vals.len} values, expected ${inp}')
			}
			for blk in 0 .. inp / 128 {
				for i in 0 .. 128 {
					vec[i] = vals[blk * 128 + i]
				}
				exlr8_fwht_128(mut vec)!
				for i in 0 .. 128 {
					vals[blk * 128 + i] = vec[i]
				}
			}
			for c in 0 .. inp {
				hf[r * inp + c] = suh[c] * vals[c] * svh[r]
			}
		}
		return hf
	}
	if fmt.kind == .int4_g32 {
		q4 := exlr8_read_tensor_bytes(&header, m.data['q4'])!
		s4 := exlr8_dense_overlay_f16_vec(&header, m.data['s4'], overlays)!
		mut hf := []f32{len: out * inp}
		if side == 'in' {
			for r in 0 .. out {
				for g in 0 .. inp / 128 {
					for j in 0 .. 64 {
						byte := q4[(g * out + r) * 64 + j]
						scale := s4[(g * out + r) * 4 + j / 16]
						col := g * 128 + j * 2
						hf[r * inp + col] = f32(int(byte & 15) - 8) * scale
						hf[r * inp + col + 1] = f32(int(byte >> 4) - 8) * scale
					}
				}
			}
		} else {
			for r in 0 .. out {
				for j in 0 .. inp / 2 {
					byte := q4[r * (inp / 2) + j]
					scale := s4[r * (inp / 32) + (2 * j) / 32]
					hf[r * inp + 2 * j] = f32(int(byte & 15) - 8) * scale
					hf[r * inp + 2 * j + 1] = f32(int(byte >> 4) - 8) * scale
				}
			}
		}
		return hf
	}
	if fmt.kind == .int8_g {
		g := fmt.group
		q8 := exlr8_dense_overlay_i8_vec(&header, m.data['q8'], overlays)!
		s8 := exlr8_dense_overlay_f16_vec(&header, m.data['s8'], overlays)!
		for v in s8 {
			if math.is_nan(v) || math.is_inf(v, 0) || v < 0 {
				return error('EXLR8 ${f.path}: ${m.base} int8 scales must be finite and >= 0')
			}
		}
		mut hf := []f32{len: out * inp}
		if side == 'in' {
			for r in 0 .. out {
				for gg in 0 .. inp / 128 {
					for kk in 0 .. 128 {
						qv := q8[(gg * out + r) * 128 + kk]
						if qv == i8(-128) {
							return error('EXLR8 ${f.path}: ${m.base} int8 code -128 is not a code')
						}
						col := gg * 128 + kk
						scale := s8[(gg * out + r) * (128 / g) + kk / g]
						hf[r * inp + col] = f32(qv) * scale
					}
				}
			}
		} else {
			for r in 0 .. out {
				for c in 0 .. inp {
					qv := q8[r * inp + c]
					if qv == i8(-128) {
						return error('EXLR8 ${f.path}: ${m.base} int8 code -128 is not a code')
					}
					hf[r * inp + c] = f32(qv) * s8[r * (inp / g) + c / g]
				}
			}
		}
		return hf
	}
	if fmt.kind == .mxfp8 {
		fp8r := exlr8_read_tensor_bytes(&header, m.data['fp8'])!
		e8 := exlr8_dense_overlay_bytes(&header, m.data['e8m0'], overlays)!
		mut hf := []f32{len: out * inp}
		for r in 0 .. out {
			for c in 0 .. inp {
				scale := exlr8_dense_e8m0(e8[r * (inp / 32) + c / 32])!
				hf[r * inp + c] = exlr8_dense_e4m3(fp8r[r * inp + c])! * scale
			}
		}
		return hf
	}
	if fmt.kind == .fp8_b128 {
		fp8r := exlr8_read_tensor_bytes(&header, m.data['fp8'])!
		scale := exlr8_dense_overlay_f32_vec(&header, m.data['scale'], overlays)!
		scols := exlr8_dense_ceil_div(inp, 128)
		mut hf := []f32{len: out * inp}
		for r in 0 .. out {
			for c in 0 .. inp {
				sc := scale[(r / 128) * scols + c / 128]
				hf[r * inp + c] = exlr8_dense_e4m3(fp8r[r * inp + c])! * sc
			}
		}
		return hf
	}
	if fmt.kind == .fp8_b32 {
		fp8r := exlr8_read_tensor_bytes(&header, m.data['fp8'])!
		e8 := exlr8_dense_overlay_bytes(&header, m.data['e8m0'], overlays)!
		mut hf := []f32{len: out * inp}
		if side == 'in' {
			srows := exlr8_dense_ceil_div(out, 32)
			for r in 0 .. out {
				for g in 0 .. inp / 128 {
					for kk in 0 .. 128 {
						col := g * 128 + kk
						qv := fp8r[(g * out + r) * 128 + kk]
						scale := exlr8_dense_e8m0(e8[(g * srows + r / 32) * 4 + kk / 32])!
						hf[r * inp + col] = exlr8_dense_e4m3(qv)! * scale
					}
				}
			}
		} else {
			scols := exlr8_dense_ceil_div(inp, 32)
			for r in 0 .. out {
				for c in 0 .. inp {
					scale := exlr8_dense_e8m0(e8[(r / 32) * scols + c / 32])!
					hf[r * inp + c] = exlr8_dense_e4m3(fp8r[r * inp + c])! * scale
				}
			}
		}
		return hf
	}
	if fmt.kind == .fp8_row {
		fp8r := exlr8_read_tensor_bytes(&header, m.data['fp8'])!
		scale := exlr8_dense_overlay_f32_vec(&header, m.data['scale'], overlays)!
		mut hf := []f32{len: out * inp}
		for r in 0 .. out {
			for c in 0 .. inp {
				hf[r * inp + c] = exlr8_dense_e4m3(fp8r[r * inp + c])! * scale[r]
			}
		}
		return hf
	}
	if fmt.kind == .bf16 {
		raw := exlr8_read_tensor_bytes(&header, m.data['bf16'])!
		mut hf := []f32{len: out * inp}
		for i in 0 .. out * inp {
			hf[i] = fitq.fitq_bf16_to_f32(binary.little_endian_u16(raw[i * 2..i * 2 + 2]))
		}
		return hf
	}
	if fmt.kind == .fp32 {
		return exlr8_read_f32_vec(&header, m.data['fp32'])!
	}
	return error('EXLR8 ${f.path}: unsupported dense kind for ${m.base}')
}
