// EXLR8 dense-matrix test helpers (FORMAT.md "Dense files", "Matrix
// descriptions", "Dense codebooks", "Dense widths", "Checksums").
// Scope: CPU reference implementations used only by independent oracle tests;
// production dense decoding lives in src/loader/exlr8_dense.v.
// Targets: V 0.5.3 module loader, pure compute over caller-supplied tensors.
// Invariants: no file I/O and no JSON parsing; fail-closed validation of record
// and description fields, widths, sides/solves, and dense checksums.
module exlr8

import encoding.binary
import loader.fitq
import math

pub struct Exlr8MatrixRecord {
pub:
	format_code   int
	out_dim       int
	in_dim        int
	legacy_width  int
	side_code     int
	unit          int
	rotation_code int
	solve_code    int
	raw           [8]i64
}

pub struct Exlr8DenseDesc {
pub:
	format   Exlr8DenseFormat
	side     Exlr8Side
	unit     int
	rotation string
	solve    Exlr8Solve
}

pub struct Exlr8ResolvedMatrix {
pub:
	kind      Exlr8DenseKind
	width_k4  int // trellis/row-trellis: K in quarter units
	group     int // int8 gG: G
	out_dim   int
	in_dim    int
	side      Exlr8Side
	side_code int
	rotation  string
	solve     Exlr8Solve
	record    Exlr8MatrixRecord
}

pub struct Exlr8TensorView {
pub:
	name  string
	dtype string
	shape []i64
	data  []u8
}

// exlr8_parse_matrix_record reads the 8 little-endian I64 fields of M.record.
pub fn exlr8_parse_matrix_record(raw []u8) !Exlr8MatrixRecord {
	if raw.len != 64 {
		return error('EXLR8: matrix record has ${raw.len} bytes, expected 64')
	}
	mut v := [i64(0), 0, 0, 0, 0, 0, 0, 0]!
	for i in 0 .. 8 {
		v[i] = i64(binary.little_endian_u64(raw[i * 8..i * 8 + 8]))
	}
	for i in 0 .. 8 {
		if v[i] < i64(-2147483648) || v[i] > i64(2147483647) {
			return error('EXLR8: matrix record field ${i} out of range: ${v[i]}')
		}
	}
	return Exlr8MatrixRecord{
		format_code:   int(v[0])
		out_dim:       int(v[1])
		in_dim:        int(v[2])
		legacy_width:  int(v[3])
		side_code:     int(v[4])
		unit:          int(v[5])
		rotation_code: int(v[6])
		solve_code:    int(v[7])
		raw:           v
	}
}

fn exlr8_side_from_code(code int) !Exlr8Side {
	return match code {
		0 { Exlr8Side.replicated }
		1 { Exlr8Side.output }
		2 { Exlr8Side.input }
		else { return error('EXLR8: invalid matrix side code ${code}') }
	}
}

fn exlr8_solve_from_code(code int) !Exlr8Solve {
	return match code {
		0 { Exlr8Solve.rtn }
		1 { Exlr8Solve.hessian }
		else { return error('EXLR8: invalid matrix solve code ${code}') }
	}
}

fn exlr8_kind_is_row_major(kind Exlr8DenseKind) bool {
	return kind == .mxfp8 || kind == .fp8_b128 || kind == .fp8_row || kind == .bf16
		|| kind == .fp32 || kind == .row_trellis
}

// exlr8_resolve_matrix_legacy resolves a matrix from an older file's legacy
// record fields (FORMAT.md "Dense files"). int8 has no legacy code.
pub fn exlr8_resolve_matrix_legacy(rec Exlr8MatrixRecord) !Exlr8ResolvedMatrix {
	if rec.out_dim <= 0 || rec.in_dim <= 0 {
		return error('EXLR8: matrix record dims ${rec.out_dim}x${rec.in_dim} must be positive')
	}
	kind := exlr8_dense_kind_from_legacy(rec.format_code)!
	side := exlr8_side_from_code(rec.side_code)!
	solve := exlr8_solve_from_code(rec.solve_code)!
	mut width_k4 := 0
	mut group := 0
	if kind == .trellis || kind == .row_trellis {
		width_k4 = exlr8_legacy_width_to_k4(i64(rec.legacy_width))!
	}
	if kind == .int8_g {
		return error('EXLR8: int8 dense matrix requires a matrices description (no legacy code)')
	}
	if side == .input && exlr8_kind_is_row_major(kind) {
		return error('EXLR8: format ${kind} is row-major and cannot use side in')
	}
	return Exlr8ResolvedMatrix{
		kind:      kind
		width_k4:  width_k4
		group:     group
		out_dim:   rec.out_dim
		in_dim:    rec.in_dim
		side:      side
		side_code: rec.side_code
		rotation:  ''
		solve:     solve
		record:    rec
	}
}

// exlr8_resolve_matrix_record validates a newer file's `matrices` description
// against the stored legacy record fields and returns the resolved matrix.
pub fn exlr8_resolve_matrix_record(rec Exlr8MatrixRecord, desc Exlr8DenseDesc, rotations []string) !Exlr8ResolvedMatrix {
	if rec.out_dim <= 0 || rec.in_dim <= 0 {
		return error('EXLR8: matrix record dims ${rec.out_dim}x${rec.in_dim} must be positive')
	}
	kind := desc.format.kind
	if desc.side == .input && exlr8_kind_is_row_major(kind) {
		return error('EXLR8: format ${kind} is row-major and cannot use side in')
	}
	// field 0: kind (0 for int8)
	want0 := exlr8_dense_legacy_code(kind)
	if rec.format_code != want0 {
		return error('EXLR8: record format ${rec.format_code} != described ${want0}')
	}
	// field 3: legacy width (trellis/row-trellis), else 0
	mut want3 := i64(0)
	if kind == .trellis || kind == .row_trellis {
		want3 = exlr8_legacy_width(desc.format.width_k4)
	}
	if i64(rec.legacy_width) != want3 {
		return error('EXLR8: record width ${rec.legacy_width} != described ${want3}')
	}
	side_code := exlr8_side_code(desc.side)
	if rec.side_code != side_code {
		return error('EXLR8: record side ${rec.side_code} != described ${side_code}')
	}
	if rec.unit != desc.unit {
		return error('EXLR8: record unit ${rec.unit} != described ${desc.unit}')
	}
	// field 6: rotation (0 = own, else index+1 in the file's rotation list)
	mut want_rot := i64(-1)
	if desc.rotation == 'own' {
		want_rot = 0
	} else {
		for i, r in rotations {
			if r == desc.rotation {
				want_rot = i64(i + 1)
				break
			}
		}
	}
	if rec.rotation_code != 0 && i64(rec.rotation_code) != want_rot {
		return error('EXLR8: record rotation ${rec.rotation_code} != described ${desc.rotation}')
	}
	solve_code := exlr8_solve_code(desc.solve)
	if rec.solve_code != solve_code {
		return error('EXLR8: record solve ${rec.solve_code} != described ${solve_code}')
	}
	return Exlr8ResolvedMatrix{
		kind:      kind
		width_k4:  desc.format.width_k4
		group:     desc.format.group
		out_dim:   rec.out_dim
		in_dim:    rec.in_dim
		side:      desc.side
		side_code: side_code
		rotation:  desc.rotation
		solve:     desc.solve
		record:    rec
	}
}

pub fn exlr8_tensor_view(name string, dtype string, shape []i64, data []u8) !Exlr8TensorView {
	if name.len == 0 {
		return error('EXLR8: tensor view has empty name')
	}
	if shape.len == 0 {
		return error('EXLR8: tensor ${name} has empty shape')
	}
	for s in shape {
		if s < 0 {
			return error('EXLR8: tensor ${name} has negative shape dim ${s}')
		}
	}
	return Exlr8TensorView{
		name:  name
		dtype: dtype
		shape: shape.clone()
		data:  data
	}
}

fn exlr8_dtype_size(dtype string) !u64 {
	return match dtype {
		'U8', 'I8', 'F8_E4M3', 'F8_E4M3FN' { u64(1) }
		'F16', 'BF16', 'I16', 'U16' { u64(2) }
		'F32', 'I32', 'U32' { u64(4) }
		'I64', 'U64', 'F64' { u64(8) }
		else { return error('EXLR8: unsupported tensor dtype ${dtype}') }
	}
}

fn exlr8_tensor_get(t map[string]Exlr8TensorView, key string, dtype string, shape []i64) !Exlr8TensorView {
	tv := t[key] or { return error('EXLR8: missing tensor ${key}') }
	if tv.dtype != dtype {
		return error('EXLR8: tensor ${key} dtype ${tv.dtype}, expected ${dtype}')
	}
	if tv.shape.len != shape.len {
		return error('EXLR8: tensor ${key} rank ${tv.shape.len}, expected ${shape.len}')
	}
	mut elems := u64(1)
	for i in 0 .. shape.len {
		if tv.shape[i] != shape[i] {
			return error('EXLR8: tensor ${key} shape ${tv.shape}, expected ${shape}')
		}
		elems *= u64(shape[i])
	}
	item := exlr8_dtype_size(dtype)!
	if elems * item != u64(tv.data.len) {
		return error('EXLR8: tensor ${key} has ${tv.data.len} bytes, expected ${elems * item}')
	}
	return tv
}

fn exlr8_f32_le(b []u8, off int) f32 {
	bits := u32(b[off]) | (u32(b[off + 1]) << 8) | (u32(b[off + 2]) << 16) | (u32(b[off + 3]) << 24)
	return math.f32_from_bits(bits)
}

fn exlr8_f16_le(b []u8, off int) f32 {
	bits := u16(b[off]) | (u16(b[off + 1]) << 8)
	return fitq.fitq_f16_to_f32(bits)
}

fn exlr8_bf16_le(b []u8, off int) f32 {
	bits := u16(b[off]) | (u16(b[off + 1]) << 8)
	return math.f32_from_bits(u32(bits) << 16)
}

fn exlr8_f16_array(tv Exlr8TensorView) ![]f32 {
	if tv.data.len % 2 != 0 {
		return error('EXLR8: tensor ${tv.name} F16 byte length not even')
	}
	mut out := []f32{len: tv.data.len / 2}
	for i in 0 .. out.len {
		out[i] = exlr8_f16_le(tv.data, i * 2)
	}
	return out
}

fn exlr8_ceil_div(a int, b int) int {
	return (a + b - 1) / b
}

// exlr8_decode_dense_matrix decodes one dense matrix to HF row-major (out, in)
// f32. tensors maps data suffixes (trellis, suh, svh, rows, q4, s4, q8, s8,
// fp8, e8m0, scale, bf16, fp32) to tensor views.
pub fn exlr8_decode_dense_matrix(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView, codebook Exlr8Codebook) ![]f32 {
	out := res.out_dim
	inp := res.in_dim
	if out <= 0 || inp <= 0 {
		return error('EXLR8: matrix dims ${out}x${inp} must be positive')
	}
	match res.kind {
		.trellis {
			return exlr8_decode_dense_trellis(res, tensors, codebook)
		}
		.row_trellis {
			return exlr8_decode_dense_rows(res, tensors, codebook)
		}
		.int4_g32 {
			return exlr8_decode_dense_int4(res, tensors)
		}
		.int8_g {
			return exlr8_decode_dense_int8(res, tensors)
		}
		.mxfp8 {
			return exlr8_decode_dense_mxfp8(res, tensors)
		}
		.fp8_b128 {
			return exlr8_decode_dense_fp8_b128(res, tensors)
		}
		.fp8_b32 {
			return exlr8_decode_dense_fp8_b32(res, tensors)
		}
		.fp8_row {
			return exlr8_decode_dense_fp8_row(res, tensors)
		}
		.bf16 {
			return exlr8_decode_dense_flat(res, tensors, 'bf16', 'BF16')
		}
		.fp32 {
			return exlr8_decode_dense_flat(res, tensors, 'fp32', 'F32')
		}
	}
	return error('EXLR8: unhandled dense kind')
}

fn exlr8_decode_dense_trellis(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView, cb Exlr8Codebook) ![]f32 {
	out := res.out_dim
	inp := res.in_dim
	k4 := res.width_k4
	tb := exlr8_tile_bytes(k4)
	mut entries := 0
	mut ent_bytes := 0
	if res.side == .input {
		if inp % 128 != 0 {
			return error('EXLR8: trellis side in requires input ${inp} multiple of 128')
		}
		entries = inp / 128
		ent_bytes = (out / 128) * 64 * tb
		if out % 128 != 0 {
			return error('EXLR8: trellis side in requires output ${out} multiple of 128')
		}
	} else {
		if out % 128 != 0 {
			return error('EXLR8: trellis side out requires output ${out} multiple of 128')
		}
		if inp % 16 != 0 {
			return error('EXLR8: trellis requires input ${inp} multiple of 16')
		}
		entries = out / 128
		ent_bytes = (inp / 16) * 8 * tb
	}
	trellis := exlr8_tensor_get(tensors, 'trellis', 'U8', [i64(entries), i64(ent_bytes)])!
	suh := exlr8_f16_array(exlr8_tensor_get(tensors, 'suh', 'F16', [i64(inp)])!)!
	svh := exlr8_f16_array(exlr8_tensor_get(tensors, 'svh', 'F16', [i64(out)])!)!
	mut t := []f32{len: inp * out}
	if res.side == .input {
		for g in 0 .. entries {
			ent := trellis.data[g * ent_bytes..(g + 1) * ent_bytes]
			m := exlr8_tiles_in_major(ent, k4, out, cb)!
			for r in 0 .. 128 {
				for c in 0 .. out {
					t[(g * 128 + r) * out + c] = m[r * out + c]
				}
			}
		}
	} else {
		for g in 0 .. entries {
			ent := trellis.data[g * ent_bytes..(g + 1) * ent_bytes]
			m := exlr8_tiles_out_major(ent, k4, inp, 128, cb)!
			for r in 0 .. inp {
				for c in 0 .. 128 {
					t[r * out + g * 128 + c] = m[r * 128 + c]
				}
			}
		}
	}
	w := exlr8_reconstruct_f32(t, inp, out, suh, svh)!
	return exlr8_transpose_f32(w, inp, out)!
}

fn exlr8_decode_dense_rows(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView, cb Exlr8Codebook) ![]f32 {
	out := res.out_dim
	inp := res.in_dim
	k4 := res.width_k4
	exlr8_check_width(k4, exlr8_codebook_name(cb))!
	if inp % 256 != 0 {
		return error('EXLR8: row trellis requires input ${inp} multiple of 256')
	}
	row_bytes := (inp / 256) * exlr8_tile_bytes(k4)
	rows := exlr8_tensor_get(tensors, 'rows', 'U8', [i64(out), i64(row_bytes)])!
	suh := exlr8_f16_array(exlr8_tensor_get(tensors, 'suh', 'F16', [i64(inp)])!)!
	svh := exlr8_f16_array(exlr8_tensor_get(tensors, 'svh', 'F16', [i64(out)])!)!
	mut w := []f32{len: out * inp}
	for r in 0 .. out {
		raw := rows.data[r * row_bytes..(r + 1) * row_bytes]
		v := exlr8_decode_tiles_stream(raw, k4, cb)!
		for block in 0 .. inp / 128 {
			mut vec := []f32{len: 128}
			for c in 0 .. 128 {
				vec[c] = v[block * 128 + c]
			}
			exlr8_fwht_128(mut vec)!
			for c in 0 .. 128 {
				w[r * inp + block * 128 + c] = vec[c] * suh[block * 128 + c] * svh[r]
			}
		}
	}
	return w
}

fn exlr8_decode_dense_int4(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView) ![]f32 {
	out := res.out_dim
	inp := res.in_dim
	if inp % 32 != 0 {
		return error('EXLR8: int4 g32 requires input ${inp} multiple of 32')
	}
	mut q4 := Exlr8TensorView{}
	mut s4 := Exlr8TensorView{}
	if res.side == .input {
		if inp % 128 != 0 {
			return error('EXLR8: int4 side in requires input ${inp} multiple of 128')
		}
		q4 = exlr8_tensor_get(tensors, 'q4', 'U8', [i64(inp / 128), i64(out), 64])!
		s4 = exlr8_tensor_get(tensors, 's4', 'F16', [i64(inp / 128), i64(out), 4])!
	} else {
		q4 = exlr8_tensor_get(tensors, 'q4', 'U8', [i64(out), i64(inp / 2)])!
		s4 = exlr8_tensor_get(tensors, 's4', 'F16', [i64(out), i64(inp / 32)])!
	}
	mut w := []f32{len: out * inp}
	for r in 0 .. out {
		for c in 0 .. inp {
			mut byte := u8(0)
			mut s_off := 0
			if res.side == .input {
				g := c / 128
				within := c % 128
				byte = q4.data[(g * out + r) * 64 + within / 2]
				s_off = ((g * out + r) * 4 + within / 32) * 2
			} else {
				byte = q4.data[r * (inp / 2) + c / 2]
				s_off = (r * (inp / 32) + c / 32) * 2
			}
			nib := if (c & 1) == 0 { byte & 0x0f } else { (byte >> 4) & 0x0f }
			w[r * inp + c] = f32(int(nib) - 8) * exlr8_f16_le(s4.data, s_off)
		}
	}
	return w
}

fn exlr8_decode_dense_int8(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView) ![]f32 {
	out := res.out_dim
	inp := res.in_dim
	g := res.group
	if g !in [16, 32, 64, 128] {
		return error('EXLR8: int8 group size ${g} is not supported')
	}
	if inp % g != 0 {
		return error('EXLR8: int8 group size ${g} does not divide input ${inp}')
	}
	mut q8 := Exlr8TensorView{}
	mut s8 := Exlr8TensorView{}
	if res.side == .input {
		if inp % 128 != 0 {
			return error('EXLR8: int8 side in requires input ${inp} multiple of 128')
		}
		q8 = exlr8_tensor_get(tensors, 'q8', 'I8', [i64(inp / 128), i64(out), 128])!
		s8 = exlr8_tensor_get(tensors, 's8', 'F16', [i64(inp / 128), i64(out), i64(128 / g)])!
	} else {
		q8 = exlr8_tensor_get(tensors, 'q8', 'I8', [i64(out), i64(inp)])!
		s8 = exlr8_tensor_get(tensors, 's8', 'F16', [i64(out), i64(inp / g)])!
	}
	mut w := []f32{len: out * inp}
	for r in 0 .. out {
		for c in 0 .. inp {
			mut qi := 0
			mut s_off := 0
			if res.side == .input {
				blk := c / 128
				within := c % 128
				qi = ((blk * out + r) * 128 + within)
				s_off = (((blk * out + r) * (128 / g)) + within / g) * 2
			} else {
				qi = r * inp + c
				s_off = (r * (inp / g) + c / g) * 2
			}
			raw := q8.data[qi]
			code := if raw >= 128 { int(raw) - 256 } else { int(raw) }
			if code == -128 {
				return error('EXLR8: int8 code -128 is not a code')
			}
			sc := exlr8_f16_le(s8.data, s_off)
			if math.is_nan(f64(sc)) || math.is_inf(f64(sc), 0) || sc < 0 {
				return error('EXLR8: int8 scale must be finite and >= 0')
			}
			w[r * inp + c] = f32(code) * sc
		}
	}
	return w
}

fn exlr8_decode_dense_mxfp8(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView) ![]f32 {
	out := res.out_dim
	inp := res.in_dim
	if inp % 32 != 0 {
		return error('EXLR8: mxfp8 requires input ${inp} multiple of 32')
	}
	fp8 := exlr8_tensor_get(tensors, 'fp8', 'U8', [i64(out), i64(inp)])!
	e8m0 := exlr8_tensor_get(tensors, 'e8m0', 'U8', [i64(out), i64(inp / 32)])!
	mut w := []f32{len: out * inp}
	for r in 0 .. out {
		for c in 0 .. inp {
			w[r * inp + c] = exlr8_e4m3_bits_to_f32(fp8.data[r * inp + c]) * exlr8_e8m0_to_f32(e8m0.data[r * (inp / 32) + c / 32])
		}
	}
	return w
}

fn exlr8_decode_dense_fp8_b128(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView) ![]f32 {
	out := res.out_dim
	inp := res.in_dim
	rb := exlr8_ceil_div(out, 128)
	cb := exlr8_ceil_div(inp, 128)
	fp8 := exlr8_tensor_get(tensors, 'fp8', 'U8', [i64(out), i64(inp)])!
	scale := exlr8_tensor_get(tensors, 'scale', 'F32', [i64(rb), i64(cb)])!
	mut w := []f32{len: out * inp}
	for r in 0 .. out {
		for c in 0 .. inp {
			sc := exlr8_f32_le(scale.data, ((r / 128) * cb + c / 128) * 4)
			w[r * inp + c] = exlr8_e4m3_bits_to_f32(fp8.data[r * inp + c]) * sc
		}
	}
	return w
}

fn exlr8_decode_dense_fp8_b32(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView) ![]f32 {
	out := res.out_dim
	inp := res.in_dim
	mut fp8 := Exlr8TensorView{}
	mut e8m0 := Exlr8TensorView{}
	if res.side == .input {
		if inp % 128 != 0 {
			return error('EXLR8: fp8 b32 side in requires input ${inp} multiple of 128')
		}
		fp8 = exlr8_tensor_get(tensors, 'fp8', 'U8', [i64(inp / 128), i64(out), 128])!
		e8m0 = exlr8_tensor_get(tensors, 'e8m0', 'U8', [i64(inp / 128), i64(exlr8_ceil_div(out, 32)), 4])!
	} else {
		fp8 = exlr8_tensor_get(tensors, 'fp8', 'U8', [i64(out), i64(inp)])!
		e8m0 = exlr8_tensor_get(tensors, 'e8m0', 'U8', [i64(exlr8_ceil_div(out, 32)), i64(exlr8_ceil_div(inp, 32))])!
	}
	mut w := []f32{len: out * inp}
	if res.side == .input {
		srows := exlr8_ceil_div(out, 32)
		for r in 0 .. out {
			for c in 0 .. inp {
				g := c / 128
				within := c % 128
				qi := (g * out + r) * 128 + within
				si := (r / 32) * (inp / 128) * 4 + g * 4 + within / 32
				_ = srows
				w[r * inp + c] = exlr8_e4m3_bits_to_f32(fp8.data[qi]) * exlr8_e8m0_to_f32(e8m0.data[si])
			}
		}
	} else {
		scols := exlr8_ceil_div(inp, 32)
		for r in 0 .. out {
			for c in 0 .. inp {
				qi := r * inp + c
				si := (r / 32) * scols + c / 32
				w[r * inp + c] = exlr8_e4m3_bits_to_f32(fp8.data[qi]) * exlr8_e8m0_to_f32(e8m0.data[si])
			}
		}
	}
	return w
}

fn exlr8_decode_dense_fp8_row(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView) ![]f32 {
	out := res.out_dim
	inp := res.in_dim
	fp8 := exlr8_tensor_get(tensors, 'fp8', 'U8', [i64(out), i64(inp)])!
	scale := exlr8_tensor_get(tensors, 'scale', 'F32', [i64(out)])!
	mut w := []f32{len: out * inp}
	for r in 0 .. out {
		sc := exlr8_f32_le(scale.data, r * 4)
		for c in 0 .. inp {
			w[r * inp + c] = exlr8_e4m3_bits_to_f32(fp8.data[r * inp + c]) * sc
		}
	}
	return w
}

fn exlr8_decode_dense_flat(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView, key string, dtype string) ![]f32 {
	out := res.out_dim
	inp := res.in_dim
	tv := exlr8_tensor_get(tensors, key, dtype, [i64(out), i64(inp)])!
	mut w := []f32{len: out * inp}
	if dtype == 'BF16' {
		for i in 0 .. w.len {
			w[i] = exlr8_bf16_le(tv.data, i * 2)
		}
	} else {
		for i in 0 .. w.len {
			w[i] = exlr8_f32_le(tv.data, i * 4)
		}
	}
	return w
}

// ------------------------------------------------------------- checksums

fn exlr8_row_slice(tv Exlr8TensorView, start_row int, count int, ctx string) ![]u8 {
	if tv.shape.len == 0 || tv.shape[0] <= 0 {
		return error('EXLR8: checksum ${ctx} tensor ${tv.name} has no rows')
	}
	n := int(tv.shape[0])
	if tv.data.len % n != 0 {
		return error('EXLR8: checksum ${ctx} tensor ${tv.name} data not row-aligned')
	}
	row_bytes := tv.data.len / n
	if start_row < 0 || start_row > n {
		return error('EXLR8: checksum ${ctx} tensor ${tv.name} row start ${start_row} out of range')
	}
	mut end := start_row + count
	if end > n {
		end = n
	}
	if end < start_row {
		return error('EXLR8: checksum ${ctx} tensor ${tv.name} invalid row range')
	}
	return tv.data[start_row * row_bytes..end * row_bytes]
}

// exlr8_dense_checksums recomputes the per-128-channel xxhash64 checksums of a
// dense matrix (FORMAT.md "Checksums"). Returns one U64 per 128-channel block of
// the sharded side (input when side=in, else output).
pub fn exlr8_dense_checksums(res Exlr8ResolvedMatrix, tensors map[string]Exlr8TensorView) ![]u64 {
	if res.side == .input && exlr8_kind_is_row_major(res.kind) {
		return error('EXLR8: format ${res.kind} is row-major and cannot checksum side in')
	}
	dim := if res.side == .input { res.in_dim } else { res.out_dim }
	nb := exlr8_ceil_div(dim, 128)
	mut sums := []u64{len: nb}
	for b in 0 .. nb {
		mut h := exlr8_xxh64_new()
		start := b * 128
		match res.kind {
			.trellis {
				ent := tensors['trellis'] or { return error('EXLR8: missing tensor trellis') }
				own_key := if res.side == .input { 'suh' } else { 'svh' }
				other_key := if res.side == .input { 'svh' } else { 'suh' }
				ent_slice := exlr8_row_slice(ent, b, 1, 'trellis')!
				own := tensors[own_key] or { return error('EXLR8: missing tensor ${own_key}') }
				other := tensors[other_key] or { return error('EXLR8: missing tensor ${other_key}') }
				h.update(ent_slice)
				h.update(exlr8_row_slice(own, start, 128, own_key)!)
				h.update(other.data)
			}
			.row_trellis {
				rows := tensors['rows'] or { return error('EXLR8: missing tensor rows') }
				svh := tensors['svh'] or { return error('EXLR8: missing tensor svh') }
				suh := tensors['suh'] or { return error('EXLR8: missing tensor suh') }
				h.update(exlr8_row_slice(rows, start, 128, 'rows')!)
				h.update(exlr8_row_slice(svh, start, 128, 'svh')!)
				h.update(suh.data)
			}
			.int4_g32, .fp8_b32, .int8_g {
				if res.side == .input {
					keys := match res.kind {
						.int4_g32 { ['q4', 's4'] }
						.int8_g { ['q8', 's8'] }
						else { ['fp8', 'e8m0'] }
					}
					for key in keys {
						tv := tensors[key] or { return error('EXLR8: missing tensor ${key}') }
						h.update(exlr8_row_slice(tv, b, 1, key)!)
					}
				} else if res.kind == .fp8_b32 {
					fp8 := tensors['fp8'] or { return error('EXLR8: missing tensor fp8') }
					e8m0 := tensors['e8m0'] or { return error('EXLR8: missing tensor e8m0') }
					h.update(exlr8_row_slice(fp8, start, 128, 'fp8')!)
					h.update(exlr8_row_slice(e8m0, 4 * b, 4, 'e8m0')!)
				} else {
					keys := if res.kind == .int4_g32 { ['q4', 's4'] } else { ['q8', 's8'] }
					for key in keys {
						tv := tensors[key] or { return error('EXLR8: missing tensor ${key}') }
						h.update(exlr8_row_slice(tv, start, 128, key)!)
					}
				}
			}
			.fp8_b128 {
				fp8 := tensors['fp8'] or { return error('EXLR8: missing tensor fp8') }
				scale := tensors['scale'] or { return error('EXLR8: missing tensor scale') }
				h.update(exlr8_row_slice(fp8, start, 128, 'fp8')!)
				h.update(exlr8_row_slice(scale, b, 1, 'scale')!)
			}
			else {
				keys := match res.kind {
					.mxfp8 { ['fp8', 'e8m0'] }
					.fp8_row { ['fp8', 'scale'] }
					.bf16 { ['bf16'] }
					.fp32 { ['fp32'] }
					else { []string{} }
				}
				for key in keys {
					tv := tensors[key] or { return error('EXLR8: missing tensor ${key}') }
					h.update(exlr8_row_slice(tv, start, 128, key)!)
				}
			}
		}
		sums[b] = h.digest()
	}
	return sums
}


// exlr8_reconstruct_f16_bits is the test-side f16 reconstruction helper.
pub fn exlr8_reconstruct_f16_bits(t []f32, k_dim int, n_dim int, suh []f32, svh []f32) ![]u16 {
	w := exlr8_reconstruct_f32(t, k_dim, n_dim, suh, svh)!
	return exlr8_dense_to_f16_bits(w)
}

fn exlr8_test_core_i64_bytes(vals []i64) []u8 {
	mut raw := []u8{len: vals.len * 8}
	for i, v in vals {
		u := u64(v)
		for j in 0 .. 8 {
			raw[i * 8 + j] = u8((u >> (j * 8)) & 0xff)
		}
	}
	return raw
}

fn test_exlr8_core_dense_record_and_view_validation() {
	// Legacy fp32 record: format=7, out=4, in=2, width=0, side=0, unit=0,
	// rotation=0, solve=0.
	raw := exlr8_test_core_i64_bytes([i64(7), i64(4), i64(2), i64(0), i64(0), i64(0),
		i64(0), i64(0)])
	rec := exlr8_parse_matrix_record(raw)!
	assert rec.format_code == 7 && rec.out_dim == 4 && rec.in_dim == 2
	res := exlr8_resolve_matrix_legacy(rec)!
	assert res.kind == .fp32 && res.out_dim == 4 && res.in_dim == 2
	assert res.side == .replicated && res.solve == .rtn
	// Truncated record fails closed.
	mut short_failed := false
	exlr8_parse_matrix_record(raw[..63]) or { short_failed = true }
	assert short_failed
	// Record field outside int32 range fails closed.
	raw_big := exlr8_test_core_i64_bytes([i64(7), i64(4294967296), i64(2), i64(0),
		i64(0), i64(0), i64(0), i64(0)])
	mut big_failed := false
	exlr8_parse_matrix_record(raw_big) or { big_failed = true }
	assert big_failed
	// Non-positive dims rejected by resolver.
	raw_zero := exlr8_test_core_i64_bytes([i64(7), i64(0), i64(2), i64(0), i64(0),
		i64(0), i64(0), i64(0)])
	rec_zero := exlr8_parse_matrix_record(raw_zero)!
	mut dim_failed := false
	exlr8_resolve_matrix_legacy(rec_zero) or { dim_failed = true }
	assert dim_failed
	// Row-major format cannot use side=in.
	raw_row := exlr8_test_core_i64_bytes([i64(3), i64(4), i64(2), i64(0), i64(2),
		i64(0), i64(0), i64(0)])
	rec_row := exlr8_parse_matrix_record(raw_row)!
	mut side_failed := false
	exlr8_resolve_matrix_legacy(rec_row) or { side_failed = true }
	assert side_failed
	// Tensor views require a name, a shape and non-negative dims.
	tv := exlr8_tensor_view('q_proj.w', 'F32', [i64(4), i64(2)], []u8{len: 32})!
	assert tv.name == 'q_proj.w' && tv.shape.len == 2 && tv.data.len == 32
	mut no_name_failed := false
	exlr8_tensor_view('', 'F32', [i64(4)], []u8{len: 16}) or { no_name_failed = true }
	assert no_name_failed
	mut neg_shape_failed := false
	exlr8_tensor_view('q', 'F32', [i64(-1), i64(2)], []u8{len: 16}) or {
		neg_shape_failed = true
	}
	assert neg_shape_failed
}
