module fitq

// FITQ v1.0 container/header parser (FORMAT.md §2-§5, §11.1).
// Every container, layout, integrity, source-file, name and per-record value rule is
// enforced on open; invalid files are refused with an error naming the field.
// Container version dispatch is explicit: version 1 is fully supported; any other
// version (including a future v2) fails closed until a real v2 contract exists.

import crypto.sha256
import math
import os

pub const fitq_container_magic = 'FITQ'
pub const fitq_extension = '.fitq'
const fitq_hash_chunk = u64(1 << 26)

pub enum FitqContainerVersion {
	v1
}

pub fn fitq_supported_container_versions() []u32 {
	return [u32(1)]
}

pub fn fitq_parse_container_version(version u32) !FitqContainerVersion {
	return match version {
		1 { FitqContainerVersion.v1 }
		else {
			return error('FITQ container version: ${version} is not supported (supported versions: 1; no v2 specification is published upstream — fail closed)')
		}
	}
}

pub fn fitq_is_extension(path string) bool {
	return path.to_lower().ends_with(fitq_extension)
}

pub fn fitq_detect_magic(data []u8) bool {
	return data.len >= 4 && data[0] == u8(`F`) && data[1] == u8(`I`) && data[2] == u8(`T`)
		&& data[3] == u8(`Q`)
}

pub struct FitqNames {
pub mut:
	layers    string
	experts   string
	embedding string
	head      string
}

pub struct FitqPart {
pub mut:
	offset u64
	nbytes u64
}

pub struct FitqSourceFile {
pub mut:
	bytes  u64
	sha256 string
}

pub struct FitqDrafterInfo {
pub mut:
	has_drafter     bool
	model_type      string
	config_sha256   string
	weights_sha256  string
	has_weights_sha bool
	linear          string
	linear_re       string
	source_prefix   string
}

pub struct FitqTensorInfo {
pub mut:
	name       string
	kind       FitqKind
	kind_name  string
	has_code   bool
	code       FitqCode
	code_name  string
	effort     string
	dtype      string
	shape      []i64
	layer      i64
	role       string
	unit       f32
	centre     f64
	l          int
	ks         int
	v          int
	rot_in     int
	rot_out    int
	sign_in    string
	has_signin bool
	n          int
	block      int
	parts      map[string]FitqPart
}

pub struct FitqSource {
pub mut:
	is_buffer bool
	buf       []u8
	path      string
	file_size u64
}

pub struct FitqFile {
pub mut:
	version            FitqContainerVersion
	container_version  u32
	path               string
	folder             string
	file_size          u64
	header_len         u64
	payload_offset     u64
	payload_len        u64
	header_text        string
	snapshot           string
	names              FitqNames
	weights_sha256     string
	tensor_sha256      map[string]string
	has_source_files   bool
	source_files       map[string]FitqSourceFile
	has_drafter        bool
	drafter            FitqDrafterInfo
	has_meta_model     bool
	model_type         string
	config_sha256      string
	has_partial        bool
	has_meta_sizes     bool
	has_meta_stats     bool
	tensors            map[string]FitqTensorInfo
	tensor_names       []string
	src FitqSource
}

fn fitq_rd_u32_le(b []u8, off int) u32 {
	return u32(b[off]) | (u32(b[off + 1]) << 8) | (u32(b[off + 2]) << 16) | (u32(b[off + 3]) << 24)
}

fn fitq_rd_u64_le(b []u8, off int) u64 {
	return u64(fitq_rd_u32_le(b, off)) | (u64(fitq_rd_u32_le(b, off + 4)) << 32)
}

fn fitq_hash_hex(data []u8) string {
	return sha256.sum(data).hex()
}

fn fitq_new_file_source(path string) !FitqSource {
	if !os.is_file(path) {
		return error('FITQ file: not a file: ${path}')
	}
	sz := os.file_size(path)
	return FitqSource{
		is_buffer: false
		path:      path
		file_size: sz
	}
}


pub fn (s &FitqSource) read_range(off u64, n u64) ![]u8 {
	if n == 0 {
		return []u8{}
	}
	if n > u64(0x7fffffff) {
		return error('FITQ read: range length ${n} exceeds 2 GiB cap')
	}
	if off > s.file_size || n > s.file_size - off {
		return error('FITQ read: range [${off}, ${n}] exceeds source size ${s.file_size}')
	}
	if s.is_buffer {
		if off > u64(s.buf.len) || n > u64(s.buf.len) - off || off + n > u64(0x7fffffff) {
			return error('FITQ read: buffer range [${off}, ${n}] exceeds buffer size ${s.buf.len}')
		}
		return s.buf[int(off)..int(off + n)]
	}
	mut f := os.open(s.path) or { return error('FITQ read: cannot open ${s.path}: ${err}') }
	defer {
		f.close()
	}
	b := f.read_bytes_at(int(n), off)
	if u64(b.len) != n {
		return error('FITQ read: short read at ${off}: ${b.len}/${n} bytes of ${s.path}')
	}
	return b
}

pub fn (s &FitqSource) hash_range(off u64, n u64) !string {
	if n == 0 {
		return fitq_hash_hex([]u8{})
	}
	if off > s.file_size || n > s.file_size - off {
		return error('FITQ hash: range [${off}, ${n}] exceeds source size ${s.file_size}')
	}
	if s.is_buffer {
		return fitq_hash_hex(s.buf[int(off)..int(off + n)])
	}
	mut f := os.open(s.path) or { return error('FITQ hash: cannot open ${s.path}: ${err}') }
	defer {
		f.close()
	}
	mut d := sha256.new()
	mut pos := off
	mut rem := n
	for rem > 0 {
		take := if rem > fitq_hash_chunk { fitq_hash_chunk } else { rem }
		part := f.read_bytes_at(int(take), pos)
		if u64(part.len) != take {
			return error('FITQ hash: short read at ${pos}: ${part.len}/${take} bytes of ${s.path}')
		}
		d.write(part)!
		pos += take
		rem -= take
	}
	return d.sum([]u8{}).hex()
}

// Hash an external source_files entry in bounded chunks (never loads the whole file).
fn fitq_hash_external_file(path string, expected u64) !string {
	if os.file_size(path) != expected {
		return error('FITQ source file: ${path}: size changed during verification')
	}
	mut f := os.open(path) or { return error('FITQ source file: open ${path}: ${err}') }
	defer {
		f.close()
	}
	mut d := sha256.new()
	mut pos := u64(0)
	for pos < expected {
		rem := expected - pos
		take := if rem > fitq_hash_chunk { fitq_hash_chunk } else { rem }
		part := f.read_bytes_at(int(take), pos)
		if u64(part.len) != take {
			return error('FITQ source file: short read at ${pos}: ${part.len}/${take} bytes of ${path}')
		}
		d.write(part)!
		pos += take
	}
	if os.file_size(path) != expected {
		return error('FITQ source file: ${path}: size ${os.file_size(path)} != ${expected}')
	}
	return d.sum([]u8{}).hex()
}

fn fitq_all_ascii_hex64(s string) bool {
	if s.len != 64 {
		return false
	}
	for i in 0 .. 64 {
		c := s[i]
		if !((c >= u8(`0`) && c <= u8(`9`)) || (c >= u8(`a`) && c <= u8(`f`))) {
			return false
		}
	}
	return true
}

fn fitq_json_str(d &FitqJsonDoc, idx int, field string) !string {
	n := d.node(idx)
	if n.kind != .strv {
		return error('FITQ header ${field}: expected string')
	}
	return n.s
}

fn fitq_json_obj(d &FitqJsonDoc, idx int, field string) !map[string]int {
	n := d.node(idx)
	if n.kind != .objv {
		return error('FITQ header ${field}: expected object')
	}
	return n.obj
}

fn fitq_obj_req(d &FitqJsonDoc, obj map[string]int, key string, field string) !int {
	_ = d
	if key !in obj {
		return error('FITQ header ${field}: missing required key ${key}')
	}
	return obj[key]
}

fn fitq_parse_i64_checked(raw string) !i64 {
	if raw.len == 0 {
		return error('FITQ integer: empty')
	}
	mut i := 0
	mut neg := false
	if raw[0] == u8(`-`) {
		neg = true
		i = 1
		if raw.len == 1 {
			return error('FITQ integer: invalid ${raw}')
		}
	}
	mut acc := u64(0)
	limit := if neg { u64(0x8000000000000000) } else { u64(0x7FFFFFFFFFFFFFFF) }
	for k in i .. raw.len {
		c := raw[k]
		if c < u8(`0`) || c > u8(`9`) {
			return error('FITQ integer: invalid digit in ${raw}')
		}
		dig := u64(c - u8(`0`))
		if acc > (limit - dig) / 10 {
			return error('FITQ integer ${raw} out of range')
		}
		acc = acc * 10 + dig
	}
	if neg {
		if acc == u64(0x8000000000000000) {
			return i64(-9223372036854775807 - 1)
		}
		return -i64(acc)
	}
	return i64(acc)
}

fn fitq_parse_u64_checked(raw string) !u64 {
	if raw.len == 0 || raw[0] == u8(`-`) {
		return error('FITQ integer: expected non-negative, got ${raw}')
	}
	mut acc := u64(0)
	for k in 0 .. raw.len {
		c := raw[k]
		if c < u8(`0`) || c > u8(`9`) {
			return error('FITQ integer: invalid digit in ${raw}')
		}
		dig := u64(c - u8(`0`))
		if acc > (u64(0xFFFFFFFFFFFFFFFF) - dig) / 10 {
			return error('FITQ integer ${raw} out of u64 range')
		}
		acc = acc * 10 + dig
	}
	return acc
}

fn fitq_json_i64_field(d &FitqJsonDoc, idx int, field string) !i64 {
	n := d.node(idx)
	if n.kind != .intv {
		return error('FITQ header ${field}: expected integer')
	}
	return fitq_parse_i64_checked(n.int_raw)
}

fn fitq_json_u64_field(d &FitqJsonDoc, idx int, field string) !u64 {
	n := d.node(idx)
	if n.kind != .intv {
		return error('FITQ header ${field}: expected integer')
	}
	return fitq_parse_u64_checked(n.int_raw)
}

fn fitq_json_real_field(d &FitqJsonDoc, idx int, field string) !f64 {
	n := d.node(idx)
	if n.kind != .realv {
		return error('FITQ header ${field}: expected real')
	}
	return n.real
}

fn fitq_checked_mul64(a u64, b u64, field string) !u64 {
	if a != 0 && b > u64(0xFFFFFFFFFFFFFFFF) / a {
		return error('FITQ ${field}: size overflow ${a} * ${b}')
	}
	return a * b
}

fn fitq_checked_add64(a u64, b u64, field string) !u64 {
	if b > u64(0xFFFFFFFFFFFFFFFF) - a {
		return error('FITQ ${field}: offset overflow ${a} + ${b}')
	}
	return a + b
}

fn fitq_is_pow2(v i64) bool {
	return v >= 1 && (v & (v - 1)) == 0
}

fn fitq_align64(x u64) u64 {
	return ((x + 63) / 64) * 64
}

fn fitq_valid_source_name(name string) bool {
	if name.len == 0 || name == '.' || name == '..' || name.ends_with(fitq_extension) {
		return false
	}
	for i in 0 .. name.len {
		c := name[i]
		ok := (c >= u8(`A`) && c <= u8(`Z`)) || (c >= u8(`a`) && c <= u8(`z`))
			|| (c >= u8(`0`) && c <= u8(`9`)) || c == u8(`_`) || c == u8(`.`) || c == u8(`-`)
		if !ok {
			return false
		}
	}
	return true
}

fn fitq_parse_record(d &FitqJsonDoc, name string, rec_idx int, tensors_obj map[string]int) !FitqTensorInfo {
	_ = tensors_obj
	rec_obj := fitq_json_obj(d, rec_idx, 'tensors[${name}]')!
	f := 'tensors[${name}]'
	kind_str := fitq_json_str(d, fitq_obj_req(d, rec_obj, 'kind', f)!, '${f}.kind')!
	kind := fitq_kind_from_name(kind_str) or { return error('${f}.kind: ${err}') }
	kind_name := fitq_kind_name(kind)

	// Common keys: kind, layer, role, shape, parts.
	layer := fitq_json_i64_field(d, fitq_obj_req(d, rec_obj, 'layer', f)!, '${f}.layer')!
	role := fitq_json_str(d, fitq_obj_req(d, rec_obj, 'role', f)!, '${f}.role')!
	shape_idx := fitq_obj_req(d, rec_obj, 'shape', f)!
	shape_node := d.node(shape_idx)
	if shape_node.kind != .arrv {
		return error('${f}.shape: expected array')
	}
	mut shape := []i64{cap: shape_node.arr.len}
	for i, s_idx in shape_node.arr {
		sv := fitq_json_i64_field(d, s_idx, '${f}.shape[${i}]')!
		if sv < 0 {
			return error('${f}.shape[${i}]: negative dimension ${sv}')
		}
		if sv > i64(1) << 40 {
			return error('${f}.shape[${i}]: dimension ${sv} exceeds limit')
		}
		shape << sv
	}
	parts_obj := fitq_json_obj(d, fitq_obj_req(d, rec_obj, 'parts', f)!, '${f}.parts')!
	mut parts := map[string]FitqPart{}
	for pn, p_idx in parts_obj {
		pn_node := d.node(p_idx)
		if pn_node.kind != .arrv || pn_node.arr.len != 2 {
			return error('${f}.parts[${pn}]: expected [integer, integer]')
		}
		off := fitq_json_u64_field(d, pn_node.arr[0], '${f}.parts[${pn}][0]')!
		nb := fitq_json_u64_field(d, pn_node.arr[1], '${f}.parts[${pn}][1]')!
		parts[pn] = FitqPart{
			offset: off
			nbytes: nb
		}
	}

	mut info := FitqTensorInfo{
		name:      name
		kind:      kind
		kind_name: kind_name
		shape:     shape
		layer:     layer
		role:      role
		parts:     parts
		centre:    0.0
		unit:      f32(1.0)
		rot_in:    1
		rot_out:   1
	}

	mut allowed := map[string]bool{}
	for k in ['kind', 'layer', 'role', 'shape', 'parts'] {
		allowed[k] = true
	}
	match kind {
		.packed {
			for k in ['code', 'effort', 'unit', 'centre', 'L', 'kS', 'V', 'rot_in', 'rot_out', 'sign_in'] {
				allowed[k] = true
			}
			if shape.len != 2 || shape[0] < 16 || shape[1] < 16 || shape[0] % 16 != 0 || shape[1] % 16 != 0 {
				return error('${f}.shape: packed shape ${shape} is not [N, K] with N, K positive multiples of 16 (and >= 16)')
			}
			code := fitq_parse_code_fields(d, rec_obj, f)!
			info.has_code = true
			info.code = code
			info.code_name = fitq_code_name(code)
			fitq_parse_rotation_fields(d, rec_obj, f, mut info, shape[1], shape[0])!
		}
		.plain8 {
			for k in ['rot_in', 'rot_out', 'sign_in'] {
				allowed[k] = true
			}
			if shape.len != 2 || shape[0] < 16 || shape[1] < 16 || shape[0] % 16 != 0 || shape[1] % 16 != 0 {
				return error('${f}.shape: plain8 shape ${shape} is not [N, K] with N, K positive multiples of 16 (and >= 16)')
			}
			fitq_parse_rotation_fields(d, rec_obj, f, mut info, shape[1], shape[0])!
		}
		.int8row {
			if shape.len != 2 || shape[0] < 1 || shape[1] < 1 {
				return error('${f}.shape: int8row shape ${shape} is not [R, d] with R, d >= 1')
			}
		}
		.packedrow {
			for k in ['code', 'effort', 'unit', 'centre', 'L', 'kS', 'V'] {
				allowed[k] = true
			}
			if shape.len != 2 || shape[0] < 1 || shape[1] < 1 {
				return error('${f}.shape: packedrow shape ${shape} is not [R, d] with R, d >= 1')
			}
			if shape[1] % 32 != 0 {
				return error('${f}.shape: packedrow d=${shape[1]} is not a multiple of 32 (§5.6)')
			}
			code := fitq_parse_code_fields(d, rec_obj, f)!
			info.has_code = true
			info.code = code
			info.code_name = fitq_code_name(code)
		}
		.exact {
			allowed['dtype'] = true
			dtype := fitq_json_str(d, fitq_obj_req(d, rec_obj, 'dtype', f)!, '${f}.dtype')!
			fitq_exact_item_size(dtype) or { return error('${f}.dtype: unknown dtype ${dtype}') }
			info.dtype = dtype
			mut prod := u64(1)
			for dim in shape {
				prod = fitq_checked_mul64(prod, u64(dim), '${f}.shape')!
			}
			if prod < 1 {
				return error('${f}.shape: exact tensor ${shape} has no element')
			}
		}
		.signs {
			for k in ['n', 'block'] {
				allowed[k] = true
			}
			n := fitq_json_i64_field(d, fitq_obj_req(d, rec_obj, 'n', f)!, '${f}.n')!
			block := fitq_json_i64_field(d, fitq_obj_req(d, rec_obj, 'block', f)!, '${f}.block')!
			if shape.len != 1 || n < 1 || n != shape[0] {
				return error('${f}.n: n=${n} does not equal shape ${shape} (or is < 1)')
			}
			if !fitq_is_pow2(block) || n % block != 0 {
				return error('${f}.block: block=${block} is not a power of two dividing n=${n}')
			}
			info.n = int(n)
			info.block = int(block)
		}
	}

	// Reject keys the kind does not define (unknown record keys are refused by a full reader).
	for key in rec_obj.keys() {
		if key !in allowed {
			return error('${f}.${key}: key not defined for kind ${kind_name}')
		}
	}
	for key in allowed.keys() {
		if key !in rec_obj {
			return error('${f}: missing required key ${key}')
		}
	}

	// Expected parts by kind (out_signs depends on rot_out for matrix kinds).
	mut exp_names := []string{}
	mut exp_sizes := []u64{}
	match kind {
		.packed {
			n := shape[0]
			k := shape[1]
			spec := fitq_code_spec(info.code)
			streams := fitq_checked_mul64(fitq_checked_mul64(u64(n) / 16, u64(k) / 16, '${f}.streams')!,
				u64(spec.w) * 4, '${f}.streams')!
			exp_names << 'streams'
			exp_sizes << streams
			exp_names << 's_row'
			exp_sizes << u64(n) * 2
			if info.rot_out > 1 {
				exp_names << 'out_signs'
				exp_sizes << 4 * ((u64(n) + 31) / 32)
			}
		}
		.plain8 {
			n := shape[0]
			k := shape[1]
			exp_names << 'u8'
			exp_sizes << fitq_checked_mul64(u64(n), u64(k), '${f}.u8')!
			exp_names << 's_row'
			exp_sizes << u64(n) * 2
			if info.rot_out > 1 {
				exp_names << 'out_signs'
				exp_sizes << 4 * ((u64(n) + 31) / 32)
			}
		}
		.int8row {
			r := shape[0]
			dd := shape[1]
			exp_names << 'scale'
			exp_sizes << u64(r) * 2
			exp_names << 'u8'
			exp_sizes << fitq_checked_mul64(u64(r), u64(dd), '${f}.u8')!
		}
		.packedrow {
			r := shape[0]
			dd := int(shape[1])
			row_words := fitq_row_words(dd, info.code)
			exp_names << 'scale'
			exp_sizes << u64(r) * 2
			exp_names << 'streams'
			exp_sizes << fitq_checked_mul64(fitq_checked_mul64(u64(r), u64(row_words), '${f}.streams')!, 4,
				'${f}.streams')!
		}
		.exact {
			itemsize := fitq_exact_item_size(info.dtype)!
			mut prod := u64(1)
			for dim in shape {
				prod = fitq_checked_mul64(prod, u64(dim), '${f}.data')!
			}
			exp_names << 'data'
			exp_sizes << fitq_checked_mul64(prod, u64(itemsize), '${f}.data')!
		}
		.signs {
			exp_names << 'bits'
			exp_sizes << 4 * ((u64(info.n) + 31) / 32)
		}
	}
	mut want := map[string]bool{}
	for i, pn in exp_names {
		want[pn] = true
		if pn !in parts {
			return error('${f}.parts: missing part ${pn}')
		}
		if parts[pn].nbytes != exp_sizes[i] {
			return error('${f}.parts[${pn}]: nbytes ${parts[pn].nbytes} != expected ${exp_sizes[i]}')
		}
	}
	for pn in parts.keys() {
		if pn !in want {
			return error('${f}.parts[${pn}]: part not defined for kind ${kind_name}')
		}
	}
	// Empty part bytes are refused (§3.3 "a part of 0 bytes does not occur").
	for pn, p in parts {
		if p.nbytes == 0 {
			return error('${f}.parts[${pn}]: zero-byte part is not allowed')
		}
	}
	return info
}

fn fitq_parse_code_fields(d &FitqJsonDoc, rec map[string]int, f string) !FitqCode {
	code_name := fitq_json_str(d, fitq_obj_req(d, rec, 'code', f)!, '${f}.code')!
	code := fitq_code_from_name(code_name) or { return error('${f}.code: ${err}') }
	spec := fitq_code_spec(code)
	_ = fitq_json_str(d, fitq_obj_req(d, rec, 'effort', f)!, '${f}.effort')!
	l := fitq_json_i64_field(d, fitq_obj_req(d, rec, 'L', f)!, '${f}.L')!
	ks := fitq_json_i64_field(d, fitq_obj_req(d, rec, 'kS', f)!, '${f}.kS')!
	v := fitq_json_i64_field(d, fitq_obj_req(d, rec, 'V', f)!, '${f}.V')!
	if l != spec.l {
		return error('${f}.L: ${l} != ${code_name} constant ${spec.l}')
	}
	if ks != spec.ks {
		return error('${f}.kS: ${ks} != ${code_name} constant ${spec.ks}')
	}
	if v != spec.v {
		return error('${f}.V: ${v} != ${code_name} constant ${spec.v}')
	}
	centre := fitq_json_real_field(d, fitq_obj_req(d, rec, 'centre', f)!, '${f}.centre')!
	if centre != fitq_code_centre(code) {
		return error('${f}.centre: ${centre} != ${code_name} constant ${fitq_code_centre(code)}')
	}
	unit_idx := fitq_obj_req(d, rec, 'unit', f)!
	unit := fitq_json_real_field(d, unit_idx, '${f}.unit')!
	if math.is_nan(unit) || math.is_inf(unit, 0) || unit <= 0.0 {
		return error('${f}.unit: ${unit} is not finite and positive')
	}
	unit_f32 := f32(unit)
	if math.is_nan(f64(unit_f32)) || math.is_inf(f64(unit_f32), 0) || f64(unit_f32) != unit {
		return error('${f}.unit: ${unit} is not exactly an fp32 value (§6.7)')
	}
	return code
}

fn fitq_parse_rotation_fields(d &FitqJsonDoc, rec map[string]int, f string, mut info FitqTensorInfo, k i64, n i64) ! {
	rot_in := fitq_json_i64_field(d, fitq_obj_req(d, rec, 'rot_in', f)!, '${f}.rot_in')!
	rot_out := fitq_json_i64_field(d, fitq_obj_req(d, rec, 'rot_out', f)!, '${f}.rot_out')!
	if !fitq_is_pow2(rot_in) || k % rot_in != 0 {
		return error('${f}.rot_in: ${rot_in} is not a power of two dividing K=${k}')
	}
	if !fitq_is_pow2(rot_out) || n % rot_out != 0 {
		return error('${f}.rot_out: ${rot_out} is not a power of two dividing N=${n}')
	}
	info.rot_in = int(rot_in)
	info.rot_out = int(rot_out)
	si_idx := fitq_obj_req(d, rec, 'sign_in', f)!
	si_node := d.node(si_idx)
	mut sign_in := ''
	if si_node.kind == .strv {
		sign_in = si_node.s
		info.has_signin = true
		info.sign_in = sign_in
	} else if si_node.kind != .nullv {
		return error('${f}.sign_in: expected string or null')
	}
	has := si_node.kind == .strv
	if has != (rot_in > 1) {
		return error('${f}.sign_in: ${if has { sign_in } else { 'null' }} with rot_in=${rot_in} (null iff rot_in == 1)')
	}
}

fn fitq_set_code_fields(d &FitqJsonDoc, rec map[string]int, f string, mut info FitqTensorInfo) ! {
	code_name := fitq_json_str(d, fitq_obj_req(d, rec, 'code', f)!, '${f}.code')!
	code := fitq_code_from_name(code_name) or { return error('${f}.code: ${err}') }
	spec := fitq_code_spec(code)
	info.code = code
	info.code_name = code_name
	info.has_code = true
	info.effort = fitq_json_str(d, fitq_obj_req(d, rec, 'effort', f)!, '${f}.effort')!
	info.l = spec.l
	info.ks = spec.ks
	info.v = spec.v
	info.centre = fitq_code_centre(code)
	unit := fitq_json_real_field(d, fitq_obj_req(d, rec, 'unit', f)!, '${f}.unit')!
	info.unit = f32(unit)
}

fn fitq_parse_source_files(d &FitqJsonDoc, meta_obj map[string]int, folder string) !map[string]FitqSourceFile {
	mut out := map[string]FitqSourceFile{}
	if 'source_files' !in meta_obj {
		return out
	}
	sf_idx := meta_obj['source_files']
	sf_obj := fitq_json_obj(d, sf_idx, 'meta.source_files')!
	for fname in sf_obj.keys() {
		if !fitq_valid_source_name(fname) {
			return error('meta.source_files[${fname}]: not a plain non-.fitq file name (letters, digits, _ . -; not ., .. or *.fitq)')
		}
		ent := fitq_json_obj(d, sf_obj[fname], 'meta.source_files[${fname}]')!
		for k in ent.keys() {
			if k != 'bytes' && k != 'sha256' {
				return error('meta.source_files[${fname}]: unexpected key ${k}')
			}
		}
		if 'bytes' !in ent || 'sha256' !in ent {
			return error('meta.source_files[${fname}]: requires exactly keys bytes and sha256')
		}
		nbytes := fitq_json_u64_field(d, ent['bytes'], 'meta.source_files[${fname}].bytes')!
		hex := fitq_json_str(d, ent['sha256'], 'meta.source_files[${fname}].sha256')!
		if !fitq_all_ascii_hex64(hex) {
			return error('meta.source_files[${fname}].sha256: not 64 lowercase hex digits')
		}
		if folder.len == 0 {
			return error('meta.source_files[${fname}]: cannot verify source file without a folder path')
		}
		full := os.join_path(folder, fname)
		if !os.is_file(full) {
			return error('meta.source_files[${fname}]: file missing in ${folder}')
		}
		real_folder := os.real_path(folder)
		real_full := os.real_path(full)
		fprefix := if real_folder.ends_with('/') { real_folder } else { real_folder + '/' }
		if !real_full.starts_with(fprefix) {
			return error('meta.source_files[${fname}]: symlink resolves outside ${folder}')
		}
		actual := os.file_size(full)
		if actual != nbytes {
			return error('meta.source_files[${fname}]: ${actual} bytes != ${nbytes}')
		}
		got := fitq_hash_external_file(full, nbytes)!
		if got != hex {
			return error('meta.source_files[${fname}]: sha256 ${got} != ${hex}')
		}
		out[fname] = FitqSourceFile{
			bytes:  nbytes
			sha256: hex
		}
	}
	return out
}

fn fitq_parse_drafter(d &FitqJsonDoc, meta_obj map[string]int) !FitqDrafterInfo {
	mut info := FitqDrafterInfo{}
	if 'drafter' !in meta_obj {
		return info
	}
	d_obj := fitq_json_obj(d, meta_obj['drafter'], 'meta.drafter')!
	if 'target' !in d_obj {
		return error('meta.drafter.target: missing required key')
	}
	t_obj := fitq_json_obj(d, d_obj['target'], 'meta.drafter.target')!
	mt := fitq_json_str(d, fitq_obj_req(d, t_obj, 'model_type', 'meta.drafter.target')!, 'meta.drafter.target.model_type')!
	if mt.len == 0 {
		return error('meta.drafter.target.model_type: must be a non-empty string')
	}
	cs := fitq_json_str(d, fitq_obj_req(d, t_obj, 'config_sha256', 'meta.drafter.target')!,
		'meta.drafter.target.config_sha256')!
	if !fitq_all_ascii_hex64(cs) {
		return error('meta.drafter.target.config_sha256: not 64 lowercase hex digits')
	}
	info.has_drafter = true
	info.model_type = mt
	info.config_sha256 = cs
	if 'weights_sha256' in t_obj {
		ws := fitq_json_str(d, t_obj['weights_sha256'], 'meta.drafter.target.weights_sha256')!
		if !fitq_all_ascii_hex64(ws) {
			return error('meta.drafter.target.weights_sha256: not 64 lowercase hex digits')
		}
		info.weights_sha256 = ws
		info.has_weights_sha = true
	}
	if 'linear' in d_obj {
		info.linear = fitq_json_str(d, d_obj['linear'], 'meta.drafter.linear')!
	}
	if 'linear_re' in d_obj {
		info.linear_re = fitq_json_str(d, d_obj['linear_re'], 'meta.drafter.linear_re')!
		fitq_validate_drafter_re(info.linear_re)!
	}
	if 'source' in d_obj {
		src_obj := fitq_json_obj(d, d_obj['source'], 'meta.drafter.source')!
		if 'prefix' in src_obj {
			info.source_prefix = fitq_json_str(d, src_obj['prefix'], 'meta.drafter.source.prefix')!
			fitq_validate_drafter_prefix(info.source_prefix)!
		}
	}
	return info
}

fn fitq_validate_drafter_re(s string) ! {
	if s.len == 0 {
		return error('meta.drafter.linear_re: must be non-empty')
	}
	for b in s.bytes() {
		if b < 0x20 || b == 0x7f {
			return error('meta.drafter.linear_re: contains control byte')
		}
	}
}

fn fitq_validate_drafter_prefix(s string) ! {
	if s.len == 0 {
		return error('meta.drafter.source.prefix: must be non-empty')
	}
	if s.contains('..') {
		return error('meta.drafter.source.prefix: disallowed traversal segment')
	}
	for b in s.bytes() {
		if b <= 0x20 || b == 0x7f {
			return error('meta.drafter.source.prefix: contains control or whitespace byte')
		}
	}
}

fn fitq_parse_header(d &FitqJsonDoc, header_text string) !FitqFile {
	root_idx := d.root
	root := fitq_json_obj(d, root_idx, 'header')!
	if root.len != 4 || 'format' !in root || 'meta' !in root || 'tensors' !in root || 'version' !in root {
		mut keys := root.keys()
		keys.sort()
		return error('FITQ header keys: ${keys} != [format, meta, tensors, version]')
	}
	fmt_str := fitq_json_str(d, root['format'], 'format')!
	if fmt_str != fitq_container_magic {
		return error('FITQ format: ${fmt_str} != ${fitq_container_magic}')
	}
	ver := fitq_json_i64_field(d, root['version'], 'version')!
	if ver != 1 {
		return error('FITQ version: ${ver} != 1')
	}
	meta_obj := fitq_json_obj(d, root['meta'], 'meta')!
	tensors_obj := fitq_json_obj(d, root['tensors'], 'tensors')!
	if tensors_obj.len == 0 {
		return error('FITQ tensors: missing, not an object, or empty')
	}

	mut snapshot := '1.0'
	if 'snapshot' in meta_obj {
		snap_node := d.node(meta_obj['snapshot'])
		if snap_node.kind != .strv {
			return error('meta.snapshot: expected string')
		}
		snapshot = snap_node.s
	}
	has_meta_sizes := 'sizes' in meta_obj
	has_meta_stats := 'stats' in meta_obj
	// FORMAT.md §4.2.1: a 1.0 header MUST NOT carry meta.sizes/meta.stats. Later 1.x
	// snapshots are add-only and may include them; they stay informational (sidecar is fitq_stats.json).
	if snapshot == '1.0' {
		if has_meta_sizes {
			return error('meta.sizes: not allowed in a FITQ 1.0 header (§4.2.1)')
		}
		if has_meta_stats {
			return error('meta.stats: not allowed in a FITQ 1.0 header (§4.2.1)')
		}
	}
	names_idx := fitq_obj_req(d, meta_obj, 'names', 'meta')!
	names_obj := fitq_json_obj(d, names_idx, 'meta.names')!
	if names_obj.len != 4 || 'layers' !in names_obj || 'experts' !in names_obj || 'embedding' !in names_obj
		|| 'head' !in names_obj {
		return error('meta.names: must be an object of exactly the four keys layers, experts, embedding, head')
	}
	mut names := FitqNames{}
	names.layers = fitq_json_str(d, names_obj['layers'], 'meta.names.layers')!
	names.experts = fitq_json_str(d, names_obj['experts'], 'meta.names.experts')!
	names.embedding = fitq_json_str(d, names_obj['embedding'], 'meta.names.embedding')!
	names.head = fitq_json_str(d, names_obj['head'], 'meta.names.head')!
	if names.layers.len == 0 || names.experts.len == 0 || names.embedding.len == 0 || names.head.len == 0 {
		return error('meta.names: all four keys layers, experts, embedding, head must be non-empty strings')
	}

	for k in ['tensor_sha256', 'weights_sha256', 'signature'] {
		if k !in meta_obj {
			return error('meta.${k}: missing integrity key')
		}
	}
	ts_idx := meta_obj['tensor_sha256']
	ts_obj := fitq_json_obj(d, ts_idx, 'meta.tensor_sha256')!
	if ts_obj.len != tensors_obj.len {
		return error('meta.tensor_sha256: names do not match tensors')
	}
	mut tensor_sha := map[string]string{}
	for tn in tensors_obj.keys() {
		if tn !in ts_obj {
			return error('meta.tensor_sha256: missing tensor ${tn}')
		}
		hex := fitq_json_str(d, ts_obj[tn], 'meta.tensor_sha256[${tn}]')!
		if !fitq_all_ascii_hex64(hex) {
			return error('meta.tensor_sha256[${tn}]: not 64 lowercase hex digits')
		}
		tensor_sha[tn] = hex
	}
	weights_sha := fitq_json_str(d, meta_obj['weights_sha256'], 'meta.weights_sha256')!
	if !fitq_all_ascii_hex64(weights_sha) {
		return error('meta.weights_sha256: not 64 lowercase hex digits')
	}
	signature := fitq_json_str(d, meta_obj['signature'], 'meta.signature')!
	if !fitq_all_ascii_hex64(signature) {
		return error('meta.signature: not 64 lowercase hex digits')
	}

	// Verify signature over stored header text with the 64 signature hex digits zeroed.
	sig_node := d.node(meta_obj['signature'])
	if sig_node.end - sig_node.start != 66 || header_text[sig_node.start] != u8(`"`)
		|| header_text[sig_node.end - 1] != u8(`"`) {
		return error('meta.signature: malformed string span')
	}
	needle := '"signature":"'
	mut needle_count := 0
	for i := 0; i + needle.len <= header_text.len; i++ {
		if header_text[i..i + needle.len] == needle {
			needle_count++
		}
	}
	if needle_count != 1 {
		return error('meta.signature: the byte sequence "signature":" must occur exactly once in the header text (found ${needle_count})')
	}
	mut zeroed := []u8{cap: header_text.len}
	zeroed << header_text[..sig_node.start + 1].bytes()
	zeroed << []u8{len: 64, init: u8(`0`)}
	zeroed << header_text[sig_node.end - 1..].bytes()
	got_sig := fitq_hash_hex(zeroed)
	if got_sig != signature {
		return error('meta.signature: ${signature} != ${got_sig}')
	}

	// Verify weights_sha256 over stored text spans of meta.tensor_sha256 and top-level tensors.
	t_start := d.node(ts_idx).start
	t_end := d.node(ts_idx).end
	r_start := d.node(root['tensors']).start
	r_end := d.node(root['tensors']).end
	mut wbuf := []u8{}
	wbuf << '{"tensor_sha256":'.bytes()
	wbuf << header_text[t_start..t_end].bytes()
	wbuf << ',"tensors":'.bytes()
	wbuf << header_text[r_start..r_end].bytes()
	wbuf << '}'.bytes()
	got_w := fitq_hash_hex(wbuf)
	if got_w != weights_sha {
		return error('meta.weights_sha256: ${weights_sha} != ${got_w}')
	}

	mut meta_model_type := ''
	mut meta_config_sha := ''
	mut has_meta_model := false
	if 'model' in meta_obj {
		m_obj := fitq_json_obj(d, meta_obj['model'], 'meta.model')!
		has_meta_model = true
		if 'model_type' in m_obj && d.node(m_obj['model_type']).kind == .strv {
			meta_model_type = d.node(m_obj['model_type']).s
		}
		if 'config_sha256' in m_obj && d.node(m_obj['config_sha256']).kind == .strv {
			meta_config_sha = d.node(m_obj['config_sha256']).s
		}
	}
	mut has_partial := false
	if 'partial' in meta_obj {
		pn := d.node(meta_obj['partial'])
		if pn.kind == .objv {
			has_partial = true
		} else if pn.kind != .nullv {
			return error('meta.partial: expected object or null')
		}
	}

	// Parse every tensor record.
	mut tensors := map[string]FitqTensorInfo{}
	mut names_list := []string{cap: tensors_obj.len}
	for tn in tensors_obj.keys() {
		info := fitq_parse_record(d, tn, tensors_obj[tn], tensors_obj)!
		// Fill code fields (unit/effort/etc.) which parse_record validated but did not store yet.
		// Re-extract from the record object for code kinds.
		rec_obj := d.node(tensors_obj[tn]).obj
		if info.has_code {
			mut tmp := info
			fitq_set_code_fields(d, rec_obj, 'tensors[${tn}]', mut tmp)!
			tensors[tn] = tmp
		} else {
			tensors[tn] = info
		}
		names_list << tn
	}
	names_list.sort()

	// sign_in references (after all records are known).
	mut final_names := names_list.clone()
	for tn in final_names {
		mut ti := tensors[tn]
		if ti.has_signin {
			if ti.sign_in !in tensors {
				return error('tensors[${tn}].sign_in: ${ti.sign_in} names no signs record')
			}
			s := tensors[ti.sign_in]
			if s.kind != .signs {
				return error('tensors[${tn}].sign_in: ${ti.sign_in} is not a signs record')
			}
			if s.n != int(ti.shape[1]) || s.block != ti.rot_in {
				return error('tensors[${tn}].sign_in: ${ti.sign_in} has n=${s.n}, block=${s.block}; need n=${ti.shape[1]}, block=${ti.rot_in}')
			}
		}
	}

	drafter := fitq_parse_drafter(d, meta_obj)!
	return FitqFile{
		version:           .v1
		container_version: u32(1)
		header_text:       header_text
		snapshot:          snapshot
		names:             names
		weights_sha256:    weights_sha
		tensor_sha256:     tensor_sha
		has_drafter:       drafter.has_drafter
		drafter:           drafter
		has_meta_model:    has_meta_model
		model_type:        meta_model_type
		config_sha256:     meta_config_sha
		has_partial:       has_partial
		has_meta_sizes:    has_meta_sizes
		has_meta_stats:    has_meta_stats
		tensors:           tensors
		tensor_names:      final_names
	}
}

fn fitq_validate_layout(mut f FitqFile) ! {
	mut end := u64(0)
	mut first := true
	for name in f.tensor_names {
		info := f.tensors[name]
		mut part_names := info.parts.keys()
		part_names.sort()
		for pn in part_names {
			p := info.parts[pn]
			want := if first { u64(0) } else { fitq_align64(end) }
			first = false
			field := 'tensors[${name}].parts[${pn}]'
			if p.offset != want {
				return error('${field}: offset ${p.offset} != expected ${want} (misaligned, overlapping or out of order)')
			}
			if p.offset > f.payload_len || p.nbytes > f.payload_len - p.offset {
				return error('${field}: [${p.offset}, ${p.nbytes}] runs out of the file')
			}
			if p.offset > end {
				gap := f.src.read_range(f.payload_offset + end, p.offset - end)!
				for gi, gb in gap {
					if gb != 0 {
						return error('${field}: non-zero gap byte 0x${gb:02x} at payload offset ${end + u64(gi)}')
					}
				}
			}
			end = p.offset + p.nbytes
		}
	}
	if f.payload_len != end {
		return error('FITQ file size: ${f.payload_len - end} trailing bytes after the last part')
	}
}

fn fitq_validate_hashes(mut f FitqFile) ! {
	for name in f.tensor_names {
		info := f.tensors[name]
		mut part_names := info.parts.keys()
		part_names.sort()
		mut d := sha256.new()
		for pn in part_names {
			p := info.parts[pn]
			mut pos := p.offset
			mut rem := p.nbytes
			for rem > 0 {
				take := if rem > fitq_hash_chunk { fitq_hash_chunk } else { rem }
				part := f.src.read_range(f.payload_offset + pos, take)!
				d.write(part)!
				pos += take
				rem -= take
			}
		}
		got := d.sum([]u8{}).hex()
		want := f.tensor_sha256[name]
		if got != want {
			return error('meta.tensor_sha256[${name}]: ${want} != ${got}')
		}
	}
}

const fitq_validate_chunk = u64(1 << 20)

fn fitq_validate_scale_part(f &FitqFile, name string, pn string, p FitqPart) ! {
	if p.nbytes % 2 != 0 {
		return error('tensors[${name}].parts[${pn}]: odd byte length ${p.nbytes}')
	}
	mut pos := u64(0)
	mut have_lo := false
	mut lo := u8(0)
	mut idx := u64(0)
	for pos < p.nbytes {
		rem := p.nbytes - pos
		take := if rem > fitq_validate_chunk { fitq_validate_chunk } else { rem }
		if p.offset > ~u64(0) - f.payload_offset || pos > ~u64(0) - (f.payload_offset + p.offset) {
			return error('tensors[${name}].parts[${pn}]: file offset overflows u64')
		}
		raw := f.src.read_range(f.payload_offset + p.offset + pos, take)!
		if u64(raw.len) != take {
			return error('tensors[${name}].parts[${pn}]: short read at ${pos}')
		}
		for b in raw {
			if !have_lo {
				lo = b
				have_lo = true
			} else {
				bits := u16(lo) | (u16(b) << 8)
				if (bits & u16(0x7C00)) == u16(0x7C00) {
					return error('tensors[${name}].parts[${pn}]: row scale not finite at index ${idx}')
				}
				if (bits & u16(0x7FFF)) == 0 {
					return error('tensors[${name}].parts[${pn}]: row scale zero at index ${idx}')
				}
				have_lo = false
				idx++
			}
		}
		pos += take
	}
	if have_lo {
		return error('tensors[${name}].parts[${pn}]: odd byte length ${p.nbytes}')
	}
}

fn fitq_validate_bool_part(f &FitqFile, name string, p FitqPart) ! {
	mut pos := u64(0)
	for pos < p.nbytes {
		rem := p.nbytes - pos
		take := if rem > fitq_validate_chunk { fitq_validate_chunk } else { rem }
		if p.offset > ~u64(0) - f.payload_offset || pos > ~u64(0) - (f.payload_offset + p.offset) {
			return error('tensors[${name}].parts[data]: file offset overflows u64')
		}
		raw := f.src.read_range(f.payload_offset + p.offset + pos, take)!
		for i, b in raw {
			if b > 1 {
				return error('tensors[${name}].parts[data]: BOOL byte ${b} other than 0 or 1 at index ${pos + u64(i)}')
			}
		}
		pos += take
	}
}

fn fitq_validate_values(mut f FitqFile) ! {
	for name in f.tensor_names {
		info := f.tensors[name]
		// Row scales: finite and non-zero (streamed in bounded chunks).
		for pn in ['s_row', 'scale'] {
			if pn !in info.parts {
				continue
			}
			fitq_validate_scale_part(f, name, pn, info.parts[pn])!
		}
		// Unused high sign bits must be zero.
		for pn in ['out_signs', 'bits'] {
			if pn !in info.parts {
				continue
			}
			n := if pn == 'bits' { i64(info.n) } else { info.shape[0] }
			if n % 32 != 0 {
				p := info.parts[pn]
				last_off := f.payload_offset + p.offset + p.nbytes - 4
				raw := f.src.read_range(last_off, 4)!
				word := fitq_rd_u32_le(raw, 0)
				if word >> u32(n % 32) != 0 {
					return error('tensors[${name}].parts[${pn}]: non-zero unused sign bits')
				}
			}
		}
		if info.kind == .packedrow {
			dd := int(info.shape[1])
			rows := int(info.shape[0])
			nfull := dd / 256
			r := dd % 256
			row_words := fitq_row_words(dd, info.code)
			p := info.parts['streams']
			if p.nbytes != u64(rows) * u64(row_words) * 4 {
				return error('tensors[${name}].parts[streams]: byte size ${p.nbytes} != ${rows * row_words * 4}')
			}
			if r > 0 {
				tail_words := row_words - nfull * fitq_code_w(info.code)
				mut tail := []u32{len: tail_words}
				for row in 0 .. rows {
					base_words := row * row_words + nfull * fitq_code_w(info.code)
					off := f.payload_offset + p.offset + u64(base_words) * 4
					// Read only the small tail piece for this row (bounded by 255 values).
					raw := f.src.read_range(off, u64(tail_words) * 4)!
					if raw.len != tail_words * 4 {
						return error('tensors[${name}].parts[streams]: short read of tail piece at row ${row}')
					}
					for w in 0 .. tail_words {
						tail[w] = fitq_rd_u32_le(raw, w * 4)
					}
					if !fitq_check_ring_pad_bits(info.code, tail, r) {
						return error('tensors[${name}].parts[streams]: non-zero pad bits in tail piece at row ${row} (r=${r}, code=${info.code_name})')
					}
				}
			}
		}
		if info.kind == .exact && info.dtype == 'BOOL' {
			fitq_validate_bool_part(f, name, info.parts['data'])!
		}
	}
}

fn fitq_parse_source(mut src FitqSource, path string, folder string) !FitqFile {
	if src.file_size < 16 {
		return error('FITQ prefix: file shorter than 16 bytes')
	}
	pre := src.read_range(0, 16)!
	if !fitq_detect_magic(pre) {
		return error('FITQ magic: bytes do not equal FITQ')
	}
	version_raw := fitq_rd_u32_le(pre, 4)
	_ = fitq_parse_container_version(version_raw)!
	h := fitq_rd_u64_le(pre, 8)
	if (16 + h) % 64 != 0 {
		return error('FITQ header length: 16 + ${h} is not a multiple of 64')
	}
	if h > 64 * 1024 * 1024 {
		return error('FITQ header length: ${h} exceeds 64 MiB header cap')
	}
	payload_offset := fitq_checked_add64(16, h, 'header length')!
	if payload_offset > src.file_size {
		return error('FITQ header length: 16 + ${h} runs past the end of the file (${src.file_size})')
	}
	raw_hdr := src.read_range(16, h)!
	// Strip trailing ASCII spaces and require minimal padding.
	mut text_len := raw_hdr.len
	for text_len > 0 && raw_hdr[text_len - 1] == u8(0x20) {
		text_len--
	}
	if text_len == 0 {
		return error('FITQ header padding: header is empty')
	}
	header_text := raw_hdr[..text_len].bytestr()
	if fitq_align64(16 + u64(text_len)) - 16 != h {
		return error('FITQ header padding: H = ${h} is not minimal for a ${text_len}-byte JSON text')
	}
	doc := fitq_json_parse(header_text) or { return error('${err}') }
	mut f := fitq_parse_header(&doc, header_text)!
	f.src = src
	f.path = path
	f.folder = folder
	f.file_size = src.file_size
	f.header_len = h
	f.payload_offset = payload_offset
	f.payload_len = src.file_size - payload_offset
	// Source files (verified relative to the folder).
	root_obj := doc.node(doc.root).obj
	meta_idx := root_obj['meta']
	meta_obj := doc.node(meta_idx).obj
	sf := fitq_parse_source_files(&doc, meta_obj, folder)!
	f.source_files = sf
	f.has_source_files = 'source_files' in meta_obj

	fitq_validate_layout(mut f)!
	fitq_validate_hashes(mut f)!
	fitq_validate_values(mut f)!
	return f
}

// Open a single .fitq file. `folder` defaults to the file's directory when empty.
pub fn fitq_open_file(path string) !FitqFile {
	if !os.is_file(path) {
		return error('FITQ file: not a file: ${path}')
	}
	mut src := fitq_new_file_source(path)!
	folder := os.dir(path)
	return fitq_parse_source(mut src, path, folder)
}


// Find the single *.fitq file in a model folder; zero or two-or-more fail closed (§2, §11.1).
pub fn fitq_find_folder_file(dir string) !string {
	if !os.is_dir(dir) {
		return error('FITQ folder: not a directory: ${dir}')
	}
	entries := os.ls(dir) or { return error('FITQ folder: cannot list ${dir}: ${err}') }
	mut fitqs := []string{}
	for e in entries {
		if fitq_is_extension(e) {
			full := os.join_path(dir, e)
			if os.is_file(full) {
				fitqs << e
			}
		}
	}
	fitqs.sort()
	if fitqs.len == 0 {
		return error('FITQ folder: no .fitq file in ${dir}')
	}
	if fitqs.len >= 2 {
		return error('FITQ folder: ambiguous folder with multiple .fitq files ${fitqs} in ${dir}')
	}
	return os.join_path(dir, fitqs[0])
}

// Open a FITQ model folder: exactly one *.fitq file plus verified meta.source_files.
pub fn fitq_open_folder(dir string) !FitqFile {
	path := fitq_find_folder_file(dir)!
	mut src := fitq_new_file_source(path)!
	return fitq_parse_source(mut src, path, dir)
}

// Enumerate tensor names in code-point order.
pub fn fitq_enumerate(f &FitqFile) []string {
	return f.tensor_names.clone()
}

pub fn fitq_tensor(f &FitqFile, name string) ?FitqTensorInfo {
	if name !in f.tensors {
		return none
	}
	return f.tensors[name]
}

// Read one part's raw bytes from the container.
pub fn fitq_read_part(f &FitqFile, name string, part_name string) ![]u8 {
	if name !in f.tensors {
		return error('FITQ: tensor ${name} not found')
	}
	info := f.tensors[name]
	if part_name !in info.parts {
		return error('FITQ: tensor ${name} has no part ${part_name}')
	}
	p := info.parts[part_name]
	return f.src.read_range(f.payload_offset + p.offset, p.nbytes)
}


// §4.2.4 drafter pairing: model_type + config_sha256 required, optional weights_sha256 pinned.
pub fn fitq_check_drafter(drafter &FitqFile, target &FitqFile) ! {
	if !drafter.has_drafter {
		return error('FITQ drafter pairing: ${drafter.path} is not a drafter file (meta.drafter absent)')
	}
	if !target.has_meta_model {
		return error('FITQ drafter pairing: target ${target.path} has no meta.model')
	}
	if target.model_type.len == 0 || target.config_sha256.len == 0 {
		return error('FITQ drafter pairing: target ${target.path} lacks meta.model.model_type or meta.model.config_sha256')
	}
	if drafter.drafter.model_type != target.model_type {
		return error('FITQ drafter pairing: drafter.target.model_type ${drafter.drafter.model_type} != target ${target.model_type}')
	}
	if drafter.drafter.config_sha256 != target.config_sha256 {
		return error('FITQ drafter pairing: drafter.target.config_sha256 ${drafter.drafter.config_sha256} != target ${target.config_sha256}')
	}
	if drafter.drafter.has_weights_sha {
		dsha := drafter.drafter.weights_sha256
		tsha := target.weights_sha256
		if dsha.len != tsha.len || voidptr(dsha.str) != voidptr(tsha.str) {
			if dsha != tsha {
				return error('FITQ drafter pairing: drafter.target.weights_sha256 ${dsha} != target ${tsha}')
			}
		}
	}
}

// Read fitq_stats.json from the folder; when listed in meta.source_files its bytes/sha256
// were already verified at open. Returns the raw sidecar bytes.
pub fn fitq_read_stats_sidecar(f &FitqFile) ![]u8 {
	if f.folder.len == 0 {
		return error('FITQ stats sidecar: no folder associated with ${f.path}')
	}
	full := os.join_path(f.folder, 'fitq_stats.json')
	if !os.is_file(full) {
		return error('FITQ stats sidecar: fitq_stats.json missing in ${f.folder}')
	}
	if f.has_source_files && 'fitq_stats.json' !in f.source_files {
		return error('FITQ stats sidecar: fitq_stats.json is not listed in meta.source_files')
	}
	raw := os.read_file(full) or { return error('FITQ stats sidecar: read failed: ${err}') }
	return raw.bytes()
}

// Verify every meta.source_files entry again (open already does this; exposed for callers
// that move a folder or want an explicit re-check).
pub fn fitq_validate_source_files(f &FitqFile) ! {
	if !f.has_source_files {
		return
	}
	if f.folder.len == 0 {
		return error('FITQ meta.source_files: no folder to verify against')
	}
	real_folder := os.real_path(f.folder)
	fprefix := if real_folder.ends_with('/') { real_folder } else { real_folder + '/' }
	for fname in f.source_files.keys() {
		ent := f.source_files[fname]
		full := os.join_path(f.folder, fname)
		if !os.is_file(full) {
			return error('meta.source_files[${fname}]: file missing in ${f.folder}')
		}
		real_full := os.real_path(full)
		if !real_full.starts_with(fprefix) {
			return error('meta.source_files[${fname}]: symlink resolves outside ${f.folder}')
		}
		if os.file_size(full) != ent.bytes {
			return error('meta.source_files[${fname}]: ${os.file_size(full)} bytes != ${ent.bytes}')
		}
		got := fitq_hash_external_file(full, ent.bytes)!
		if got != ent.sha256 {
			return error('meta.source_files[${fname}]: sha256 ${got} != ${ent.sha256}')
		}
	}
}
