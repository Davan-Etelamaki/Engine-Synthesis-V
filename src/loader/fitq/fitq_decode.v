module fitq

// FITQ tensor decoding API (FORMAT.md §5-§7).
// Decodes any storage kind to stored 8-bit q/u values, rotated-basis fp32, original-basis
// fp32, fp16/bf16 bits, sign bits, or integer (q - 128) bytes. Every call validates the
// record's parts and pad bits; rotation is applied in fp64 with a single round to fp32.

import math

fn fitq_bytes_to_words(raw []u8, what string) ![]u32 {
	if raw.len % 4 != 0 {
		return error('FITQ ${what}: byte length ${raw.len} is not a multiple of 4')
	}
	mut out := []u32{len: raw.len / 4}
	for i in 0 .. out.len {
		off := i * 4
		out[i] = u32(raw[off]) | (u32(raw[off + 1]) << 8) | (u32(raw[off + 2]) << 16) | (u32(raw[off + 3]) << 24)
	}
	return out
}

fn fitq_f16_part_to_f32(raw []u8, what string) ![]f32 {
	if raw.len % 2 != 0 {
		return error('FITQ ${what}: fp16 byte length ${raw.len} is odd')
	}
	mut out := []f32{len: raw.len / 2}
	for i in 0 .. out.len {
		bits := u16(raw[i * 2]) | (u16(raw[i * 2 + 1]) << 8)
		out[i] = fitq_f16_to_f32(bits)
	}
	return out
}

fn fitq_tensor_or_err(f &FitqFile, name string) !FitqTensorInfo {
	if name !in f.tensors {
		return error('FITQ: tensor ${name} not found')
	}
	return f.tensors[name]
}

pub fn fitq_checked_2d_dims(shape []i64, name string) !(int, int, int) {
	if shape.len < 2 {
		return error('FITQ ${name}: expected 2D shape, got rank ${shape.len}')
	}
	if shape[0] <= 0 || shape[1] <= 0 || shape[0] > i64(0x7fffffff) || shape[1] > i64(0x7fffffff) {
		return error('FITQ ${name}: shape ${shape} out of range')
	}
	total := u64(shape[0]) * u64(shape[1])
	if total > u64(0x7fffffff) {
		return error('FITQ ${name}: element count ${total} exceeds INT_MAX')
	}
	return int(shape[0]), int(shape[1]), int(total)
}

fn fitq_matrix_q(f &FitqFile, info &FitqTensorInfo) ![]u8 {
	match info.kind {
		.packed {
			n, k, total := fitq_checked_2d_dims(info.shape, info.name)!
			spec := fitq_code_spec(info.code)
			raw := fitq_read_part(f, info.name, 'streams')!
			words := fitq_bytes_to_words(raw, '${info.name}.streams')!
			tiles_r := n / 16
			tiles_c := k / 16
			expected_words := u64(tiles_r) * u64(tiles_c) * u64(spec.w)
			if u64(words.len) != expected_words {
				return error('FITQ ${info.name}: streams word count ${words.len} != ${expected_words}')
			}
			mut out := []u8{len: total}
			for ti in 0 .. tiles_r {
				for tj in 0 .. tiles_c {
					wi := (ti * tiles_c + tj) * spec.w
					tile := fitq_decode_ring(info.code, words[wi..wi + spec.w], 256)!
					for p in 0 .. 256 {
						row := ti * 16 + p / 16
						col := tj * 16 + p % 16
						out[row * k + col] = tile[p]
					}
				}
			}
			return out
		}
		.plain8 {
			_, _, total := fitq_checked_2d_dims(info.shape, info.name)!
			raw := fitq_read_part(f, info.name, 'u8')!
			if raw.len != total {
				return error('FITQ ${info.name}: u8 part ${raw.len} != ${total}')
			}
			return raw.clone()
		}
		.int8row {
			_, _, total := fitq_checked_2d_dims(info.shape, info.name)!
			raw := fitq_read_part(f, info.name, 'u8')!
			if raw.len != total {
				return error('FITQ ${info.name}: u8 part ${raw.len} != ${total}')
			}
			return raw.clone()
		}
		.packedrow {
			n, d, total := fitq_checked_2d_dims(info.shape, info.name)!
			spec := fitq_code_spec(info.code)
			spec_check := fitq_row_words(d, info.code)
			raw := fitq_read_part(f, info.name, 'streams')!
			words := fitq_bytes_to_words(raw, '${info.name}.streams')!
			expected_words := u64(n) * u64(spec_check)
			if u64(words.len) != expected_words {
				return error('FITQ ${info.name}: streams word count ${words.len} != ${expected_words}')
			}
			nfull := d / 256
			r := d % 256
			tail_words := (r / 4 * spec.ks + 31) / 32
			mut out := []u8{len: total}
			for row in 0 .. n {
				base := row * spec_check
				for piece in 0 .. nfull {
					wi := base + piece * spec.w
					q := fitq_decode_ring(info.code, words[wi..wi + spec.w], 256)!
					for v in 0 .. 256 {
						out[row * d + piece * 256 + v] = q[v]
					}
				}
				if r > 0 {
					wi := base + nfull * spec.w
					q := fitq_decode_ring(info.code, words[wi..wi + tail_words], r)!
					for v in 0 .. r {
						out[row * d + nfull * 256 + v] = q[v]
					}
				}
			}
			return out
		}
		.exact {
			return fitq_read_part(f, info.name, 'data')!
		}
		.signs {
			raw := fitq_read_part(f, info.name, 'bits')!
			return fitq_sign_bits(raw, info.n)!
		}
	}
	return error('FITQ ${info.name}: unsupported kind')
}

// Decode the stored 8-bit values of a tensor.
// packed / packedrow: decoded q bytes in matrix order; plain8 / int8row: stored u bytes;
// exact: raw little-endian data bytes; signs: one byte per sign (1 = -1, 0 = +1).
pub fn fitq_decode_tensor_q(f &FitqFile, name string) ![]u8 {
	info := fitq_tensor_or_err(f, name)!
	return fitq_matrix_q(f, &info)!
}

// Decode the rotated-basis (stored) fp32 values of a tensor.
// packed: §6.7 (q - c) * unit * s_row; plain8: s_row * (u - 128); int8row: scale * (u - 128);
// packedrow: §6.7 with row scale; exact: converted to fp32; signs: +-1.0.
pub fn fitq_decode_tensor_rotated_f32(f &FitqFile, name string) ![]f32 {
	info := fitq_tensor_or_err(f, name)!
	match info.kind {
		.packed, .plain8 {
			n, k, total := fitq_checked_2d_dims(info.shape, name)!
			q := fitq_matrix_q(f, &info)!
			raw_s := fitq_read_part(f, name, 's_row')!
			srow := fitq_f16_part_to_f32(raw_s, '${name}.s_row')!
			if srow.len != n {
				return error('FITQ ${name}: s_row length ${srow.len} != ${n}')
			}
			mut out := []f32{len: total}
			if info.kind == .packed {
				for r in 0 .. n {
					sr_bits := u16(raw_s[r * 2]) | (u16(raw_s[r * 2 + 1]) << 8)
					for c in 0 .. k {
						out[r * k + c] = fitq_packed_weight(info.code, q[r * k + c], info.unit, sr_bits)
					}
				}
			} else {
				for r in 0 .. n {
					sr := srow[r]
					for c in 0 .. k {
						out[r * k + c] = fitq_u8_to_weight(q[r * k + c], sr)
					}
				}
			}
			return out
		}
		.int8row, .packedrow {
			n, k, total := fitq_checked_2d_dims(info.shape, name)!
			q := fitq_matrix_q(f, &info)!
			raw_s := fitq_read_part(f, name, 'scale')!
			scale := fitq_f16_part_to_f32(raw_s, '${name}.scale')!
			if scale.len != n {
				return error('FITQ ${name}: scale length ${scale.len} != ${n}')
			}
			mut out := []f32{len: total}
			if info.kind == .int8row {
				for r in 0 .. n {
					sr := scale[r]
					for c in 0 .. k {
						out[r * k + c] = fitq_u8_to_weight(q[r * k + c], sr)
					}
				}
			} else {
				for r in 0 .. n {
					scale_bits := u16(raw_s[r * 2]) | (u16(raw_s[r * 2 + 1]) << 8)
					for c in 0 .. k {
						out[r * k + c] = fitq_packed_weight(info.code, q[r * k + c], info.unit, scale_bits)
					}
				}
			}
			return out
		}
		.exact {
			raw := fitq_read_part(f, name, 'data')!
			return fitq_exact_to_f32(info.dtype, raw)!
		}
		.signs {
			bits := fitq_sign_bits(fitq_read_part(f, name, 'bits')!, info.n)!
			mut out := []f32{len: bits.len}
			for i, b in bits {
				out[i] = if b != 0 { f32(-1.0) } else { f32(1.0) }
			}
			return out
		}
	}
	return error('FITQ ${name}: unsupported kind')
}

// Decode the original-basis fp32 values of a tensor (§7.2/§7.4 for packed and plain8;
// identity for table / exact / signs kinds).
pub fn fitq_decode_tensor_f32(f &FitqFile, name string) ![]f32 {
	info := fitq_tensor_or_err(f, name)!
	if info.kind != .packed && info.kind != .plain8 {
		return fitq_decode_tensor_rotated_f32(f, name)!
	}
	n := int(info.shape[0])
	k := int(info.shape[1])
	rot := fitq_decode_tensor_rotated_f32(f, name)!
	if info.rot_in == 1 && info.rot_out == 1 {
		return rot
	}
	mut sign_in := []u8{}
	if info.rot_in > 1 {
		sign_in = fitq_sign_bits(fitq_read_part(f, info.sign_in, 'bits')!, k)!
	}
	mut sign_out := []u8{}
	if info.rot_out > 1 {
		sign_out = fitq_sign_bits(fitq_read_part(f, name, 'out_signs')!, n)!
	}
	return fitq_unrotate_matrix(rot, n, k, info.rot_in, sign_in, info.rot_out, sign_out)!
}

// Decode a tensor to original-basis fp16 bits (RNE).
pub fn fitq_decode_tensor_f16_bits(f &FitqFile, name string) ![]u16 {
	vals := fitq_decode_tensor_f32(f, name)!
	mut out := []u16{len: vals.len}
	for i, v in vals {
		out[i] = fitq_f32_to_f16_bits(v)
	}
	return out
}

// Decode a tensor to original-basis bf16 bits (RNE).
pub fn fitq_decode_tensor_bf16_bits(f &FitqFile, name string) ![]u16 {
	vals := fitq_decode_tensor_f32(f, name)!
	mut out := []u16{len: vals.len}
	for i, v in vals {
		out[i] = fitq_bf16_from_f32(v)
	}
	return out
}

// Decode the stored integer weights as signed int8: i8(int(q) - 128). For packed / packedrow /
// plain8 / int8row this is the §9.3 universal `q ^ 0x80` form; exact and signs kinds are refused.
pub fn fitq_decode_tensor_int8(f &FitqFile, name string) ![]i8 {
	info := fitq_tensor_or_err(f, name)!
	if info.kind == .exact || info.kind == .signs {
		return error('FITQ ${name}: kind ${info.kind_name} has no int8 q representation')
	}
	q := fitq_matrix_q(f, &info)!
	mut out := []i8{len: q.len}
	for i, b in q {
		out[i] = i8(int(b) - 128)
	}
	return out
}

// Decode a signs record (or out_signs part) to per-coordinate sign bits with 1 meaning -1.
pub fn fitq_decode_tensor_signs(f &FitqFile, name string) ![]u8 {
	info := fitq_tensor_or_err(f, name)!
	if info.kind != .signs {
		return error('FITQ ${name}: kind ${info.kind_name} is not a signs record')
	}
	return fitq_sign_bits(fitq_read_part(f, name, 'bits')!, info.n)!
}

// Original-basis row RMS / finiteness helper used by diagnostics and tests.
pub fn fitq_f32_finite(vals []f32) bool {
	for v in vals {
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) {
			return false
		}
	}
	return true
}
