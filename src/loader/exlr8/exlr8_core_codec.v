module exlr8

import loader.fitq
import math

// EXLR8 low-level trellis codec primitives (FORMAT.md "Decode", "Codebook",
// "Tiles", "Native stores"). Pure compute over caller-supplied bytes: no file I/O.
//
// Widths are represented in quarter-bit units: k4 = 4*K (K0.5=2, K0.75=3,
// K1=4, K4.5=18, K6=24) so half/quarter widths stay exact integers.

const exlr8_c_mul1 = f32(0.00676727294921875) // fp16 0x1EEE
const exlr8_d_mul1 = f32(-10.3828125) // fp16 0xC931
const exlr8_inv_sqrt128 = f32(0.08838834764831845)

pub enum Exlr8Codebook {
	mcg
	mul1
	pmcgx
	pmul1x
	q7x
	mcg_f16
	mul1_f16
	pmcgx_f16
	pmul1x_f16
}

pub fn exlr8_codebook_from_name(name string) !Exlr8Codebook {
	return match name {
		'mcg' { Exlr8Codebook.mcg }
		'mul1' { Exlr8Codebook.mul1 }
		'pmcgx' { Exlr8Codebook.pmcgx }
		'pmul1x' { Exlr8Codebook.pmul1x }
		'q7x' { Exlr8Codebook.q7x }
		'mcg-f16' { Exlr8Codebook.mcg_f16 }
		'mul1-f16' { Exlr8Codebook.mul1_f16 }
		'pmcgx-f16' { Exlr8Codebook.pmcgx_f16 }
		'pmul1x-f16' { Exlr8Codebook.pmul1x_f16 }
		else { return error('EXLR8: codebook "${name}" is not supported') }
	}
}

pub fn exlr8_codebook_name(cb Exlr8Codebook) string {
	return match cb {
		.mcg { 'mcg' }
		.mul1 { 'mul1' }
		.pmcgx { 'pmcgx' }
		.pmul1x { 'pmul1x' }
		.q7x { 'q7x' }
		.mcg_f16 { 'mcg-f16' }
		.mul1_f16 { 'mul1-f16' }
		.pmcgx_f16 { 'pmcgx-f16' }
		.pmul1x_f16 { 'pmul1x-f16' }
	}
}

pub fn exlr8_codebook_is_pair(cb Exlr8Codebook) bool {
	return cb == .pmcgx || cb == .pmul1x || cb == .pmcgx_f16 || cb == .pmul1x_f16
}

pub fn exlr8_codebook_is_quad(cb Exlr8Codebook) bool {
	return cb == .q7x
}

pub fn exlr8_codebook_is_f16(cb Exlr8Codebook) bool {
	return cb == .mcg_f16 || cb == .mul1_f16 || cb == .pmcgx_f16 || cb == .pmul1x_f16
}

fn exlr8_codebook_check_width(k4 int, cb Exlr8Codebook) ! {
	exlr8_check_width(k4, exlr8_codebook_name(cb))!
}

// ----------------------------------------------------------------- E4M3
// FP8 E4M3FN: 1 sign, 4 exponent (bias 7), 3 mantissa; exp=15,m=7 is NaN; max
// finite magnitude 448. Rounding is nearest-even with saturation to +-448.

pub fn exlr8_f32_to_e4m3_bits(v f32) u8 {
	bits := math.f32_bits(v)
	sign := u8((bits >> 24) & u32(0x80))
	absb := bits & u32(0x7fffffff)
	if (absb & u32(0x7f800000)) == u32(0x7f800000) {
		if (absb & u32(0x007fffff)) != 0 {
			return sign | u8(0x7f)
		}
		return sign | u8(0x7e)
	}
	if absb >= u32(0x43e00000) { // |v| >= 448
		return sign | u8(0x7e)
	}
	if absb == 0 {
		return sign
	}
	exp := int((absb >> 23) & u32(0xff)) - 127
	mant := absb & u32(0x7fffff)
	if exp >= -6 {
		mut q := int(mant >> 20)
		rem := mant & u32(0x0fffff)
		if rem > u32(0x80000) || (rem == u32(0x80000) && (q & 1) == 1) {
			q++
		}
		mut e := exp
		if q == 8 {
			q = 0
			e++
		}
		if e > 8 || (e == 8 && q > 6) {
			return sign | u8(0x7e)
		}
		return sign | u8(((e + 7) << 3) | q)
	}
	// Subnormal grid: m * 2^-9, m in 0..7; 8 rounds up to the smallest normal.
	scaled := math.f32_from_bits(absb) * f32(512.0)
	fl := math.floor(f64(scaled))
	frac := f64(scaled) - fl
	mut n := int(fl)
	if frac > 0.5 || (frac == 0.5 && (n & 1) == 1) {
		n++
	}
	if n >= 8 {
		return sign | u8(0x08)
	}
	return sign | u8(n)
}

pub fn exlr8_e4m3_bits_to_f32(b u8) f32 {
	sign := if (b & 0x80) != 0 { f32(-1.0) } else { f32(1.0) }
	exp := int((b >> 3) & 0x0f)
	mant := int(b & 0x07)
	if exp == 15 && mant == 7 {
		// Preserve the NaN sign bit, matching the upstream/GPU E4M3 decode.
		if (b & 0x80) != 0 {
			return math.f32_from_bits(u32(0xffc00000))
		}
		return math.f32_from_bits(u32(0x7fc00000))
	}
	if exp == 0 {
		if mant == 0 {
			return sign * f32(0.0)
		}
		return sign * f32(f64(mant) * math.pow(2.0, -9.0))
	}
	return sign * f32((1.0 + f64(mant) / 8.0) * math.pow(2.0, f64(exp - 7)))
}

pub fn exlr8_e4m3_round_f32(v f32) f32 {
	return exlr8_e4m3_bits_to_f32(exlr8_f32_to_e4m3_bits(v))
}

// --------------------------------------------------------------- codebooks

fn exlr8_cb_mask(x u32) u32 {
	return (x & u32(0x8fff8fff)) ^ u32(0x3b603b60)
}

fn exlr8_cb_f16_sum(a u16, b u16) f32 {
	// EXL3 adds the two fp16 halves with half2 arithmetic: round the sum to fp16.
	return fitq.fitq_f16_to_f32(fitq.fitq_f32_to_f16_bits(fitq.fitq_f16_to_f32(a) + fitq.fitq_f16_to_f32(b)))
}

fn exlr8_mul1_byte_sum(state u32) int {
	x := (state & u32(0xffff)) * u32(0x83dcd12d)
	return int(x & 0xff) + int((x >> 8) & 0xff) + int((x >> 16) & 0xff) + int((x >> 24) & 0xff)
}

fn exlr8_mul1_value(sum int) f32 {
	// v = fp16(1024 + byte_sum) * C + D, rounded to fp16 (the reference uses
	// double for the multiply-add and then .half(); the product is exact).
	return fitq.fitq_f16_to_f32(fitq.fitq_f32_to_f16_bits(f32(f64(1024 + sum) * f64(exlr8_c_mul1) + f64(exlr8_d_mul1))))
}

fn exlr8_q7x_values(state u32) [4]f32 {
	x := u32((u64(state & u32(0xfffff)) << 12) & u64(0xffffffff))
	mut out := [f32(0.0), 0.0, 0.0, 0.0]!
	mut idx := 0
	for c in [u32(0x13755ec1), u32(0xf8d9b559)] {
		h := u32((u64(x) * u64(c)) >> 32)
		for shift in [u32(0), u32(8)] {
			six := (h >> shift) & u32(0x3f)
			mut pc := 0
			for b in 0 .. 6 {
				if ((six >> u32(b)) & 1) != 0 {
					pc++
				}
			}
			out[idx] = f32(pc - 3)
			idx++
		}
	}
	return out
}

// exlr8_codebook_values decodes one trellis state into the codebook values
// (1 for mcg/mul1, 2 for pmcgx/pmul1x, 4 for q7x). E4M3 codebooks are rounded
// to E4M3 nearest-even/clamped +-448; -f16 byte-sum codebooks return the exact
// (byte_sum - 510) * C value.
pub fn exlr8_codebook_values(state u32, cb Exlr8Codebook) []f32 {
	match cb {
		.mcg, .mcg_f16 {
			x := exlr8_cb_mask((state & u32(0xffff)) * u32(0xcbac1fed))
			v := exlr8_cb_f16_sum(u16(x & 0xffff), u16((x >> 16) & 0xffff))
			if cb == .mcg_f16 {
				return [v]
			}
			return [exlr8_e4m3_round_f32(v)]
		}
		.mul1, .mul1_f16 {
			sum := exlr8_mul1_byte_sum(state)
			if cb == .mul1_f16 {
				return [f32(sum - 510) * exlr8_c_mul1]
			}
			return [exlr8_e4m3_round_f32(exlr8_mul1_value(sum))]
		}
		.pmcgx, .pmcgx_f16 {
			w := state & u32(0xfffff)
			x1 := exlr8_cb_mask(w * u32(0xcbac1fed))
			x2 := exlr8_cb_mask(w * u32(0xbca14c51))
			v0 := exlr8_cb_f16_sum(u16(x1 & 0xffff), u16((x2 >> 16) & 0xffff))
			v1 := exlr8_cb_f16_sum(u16((x1 >> 16) & 0xffff), u16(x2 & 0xffff))
			if cb == .pmcgx_f16 {
				return [v0, v1]
			}
			return [exlr8_e4m3_round_f32(v0), exlr8_e4m3_round_f32(v1)]
		}
		.pmul1x, .pmul1x_f16 {
			w := state & u32(0xfffff)
			x1 := w * u32(0x13755ec1)
			x2 := w * u32(0xf8d9b559)
			b10 := int(x1 & 0xff)
			b11 := int((x1 >> 8) & 0xff)
			b12 := int((x1 >> 16) & 0xff)
			b13 := int((x1 >> 24) & 0xff)
			b20 := int(x2 & 0xff)
			b21 := int((x2 >> 8) & 0xff)
			b22 := int((x2 >> 16) & 0xff)
			b23 := int((x2 >> 24) & 0xff)
			s0 := b10 + b11 + b22 + b23
			s1 := b12 + b13 + b20 + b21
			if cb == .pmul1x_f16 {
				return [f32(s0 - 510) * exlr8_c_mul1, f32(s1 - 510) * exlr8_c_mul1]
			}
			return [
				exlr8_e4m3_round_f32(exlr8_mul1_value(s0)),
				exlr8_e4m3_round_f32(exlr8_mul1_value(s1)),
			]
		}
		.q7x {
			q := exlr8_q7x_values(state)
			return [q[0], q[1], q[2], q[3]]
		}
	}
	return []f32{}
}

// ------------------------------------------------------------------ tiles

pub fn exlr8_tile_bytes(k4 int) int {
	return 8 * k4
}

// exlr8_tile_perm_index maps a stream position 0..255 to the row-major index
// 16*row+col in a 16x16 (input, output) tile (exllamav3 tensor-core order).
pub fn exlr8_tile_perm_index(j int) int {
	t := j / 8
	i := j % 8
	r0 := 2 * (t % 4)
	c0 := t / 4
	row := r0 + match i % 4 {
		0 { 0 }
		1 { 1 }
		2 { 8 }
		else { 9 }
	}
	col := c0 + if i >= 4 { 8 } else { 0 }
	return row * 16 + col
}

// exlr8_tile_bits unpacks one packed tile (32*K bytes = 16*K int16 words) into
// stream bits: int16 words, each pair of words swapped, MSB first.
pub fn exlr8_tile_bits(raw []u8) ![]u8 {
	if raw.len == 0 || raw.len % 4 != 0 {
		return error('EXLR8: tile byte length ${raw.len} is not a positive multiple of 4')
	}
	bits := raw.len * 8
	mut out := []u8{len: bits}
	mut pos := 0
	for off := 0; off < raw.len; off += 4 {
		w0 := u16(raw[off]) | (u16(raw[off + 1]) << 8)
		w1 := u16(raw[off + 2]) | (u16(raw[off + 3]) << 8)
		for b in 0 .. 16 {
			out[pos] = u8((w1 >> u16(15 - b)) & 1)
			pos++
		}
		for b in 0 .. 16 {
			out[pos] = u8((w0 >> u16(15 - b)) & 1)
			pos++
		}
	}
	return out
}

// exlr8_ring_state returns the width-bit state ending at stream bit end-1,
// reading the stream as a ring.
pub fn exlr8_ring_state(bits []u8, end int, width int) !u32 {
	if bits.len == 0 {
		return error('EXLR8: empty bit stream')
	}
	if width <= 0 || width > 32 {
		return error('EXLR8: invalid state width ${width}')
	}
	n := bits.len
	mut start := (end - width) % n
	if start < 0 {
		start += n
	}
	mut st := u32(0)
	for i in 0 .. width {
		st = (st << 1) | u32(bits[(start + i) % n])
	}
	return st
}

// exlr8_decode_tile_stream decodes one tile into 256 values in stream order.
pub fn exlr8_decode_tile_stream(raw []u8, k4 int, cb Exlr8Codebook) ![]f32 {
	exlr8_codebook_check_width(k4, cb)!
	if raw.len != exlr8_tile_bytes(k4) {
		return error('EXLR8: tile has ${raw.len} bytes, expected ${exlr8_tile_bytes(k4)} for K${f64(k4) / 4.0}')
	}
	bits := exlr8_tile_bits(raw)!
	mut out := []f32{cap: 256}
	if exlr8_codebook_is_quad(cb) {
		for p in 0 .. 64 {
			st := exlr8_ring_state(bits, (p + 1) * k4, 20)!
			out << exlr8_codebook_values(st, cb)
		}
	} else if exlr8_codebook_is_pair(cb) {
		step := k4 / 2 // 2K bits per 20-bit state
		for p in 0 .. 128 {
			st := exlr8_ring_state(bits, (p + 1) * step, 20)!
			out << exlr8_codebook_values(st, cb)
		}
	} else {
		step := k4 / 4 // K bits per 16-bit state
		for i in 0 .. 256 {
			st := exlr8_ring_state(bits, (i + 1) * step, 16)!
			out << exlr8_codebook_values(st, cb)
		}
	}
	if out.len != 256 {
		return error('EXLR8: codebook ${exlr8_codebook_name(cb)} produced ${out.len} values for a tile (expected 256)')
	}
	return out
}

// exlr8_decode_tile decodes one tile into 256 f32 values in row-major
// (input, output) order (the tile placement permutation is applied).
pub fn exlr8_decode_tile(raw []u8, k4 int, cb Exlr8Codebook) ![]f32 {
	vals := exlr8_decode_tile_stream(raw, k4, cb)!
	mut out := []f32{len: 256}
	for j in 0 .. 256 {
		out[exlr8_tile_perm_index(j)] = vals[j]
	}
	return out
}

// exlr8_decode_tiles decodes n contiguous packed tiles, returning n*256 f32
// values with each tile in row-major (input, output) order.
pub fn exlr8_decode_tiles(raw []u8, k4 int, cb Exlr8Codebook) ![]f32 {
	exlr8_codebook_check_width(k4, cb)!
	tb := exlr8_tile_bytes(k4)
	if raw.len == 0 || tb <= 0 || raw.len % tb != 0 {
		return error('EXLR8: tile run length ${raw.len} is not a positive multiple of ${tb} bytes')
	}
	n := raw.len / tb
	mut out := []f32{len: n * 256}
	for t in 0 .. n {
		vals := exlr8_decode_tile(raw[t * tb..(t + 1) * tb], k4, cb)!
		for i in 0 .. 256 {
			out[t * 256 + i] = vals[i]
		}
	}
	return out
}

// exlr8_decode_tiles_stream decodes n contiguous packed tiles into n*256 f32
// values in stream order (no placement permutation; used by row trellis).
pub fn exlr8_decode_tiles_stream(raw []u8, k4 int, cb Exlr8Codebook) ![]f32 {
	exlr8_codebook_check_width(k4, cb)!
	tb := exlr8_tile_bytes(k4)
	if raw.len == 0 || tb <= 0 || raw.len % tb != 0 {
		return error('EXLR8: tile run length ${raw.len} is not a positive multiple of ${tb} bytes')
	}
	n := raw.len / tb
	mut out := []f32{len: n * 256}
	for t in 0 .. n {
		vals := exlr8_decode_tile_stream(raw[t * tb..(t + 1) * tb], k4, cb)!
		for i in 0 .. 256 {
			out[t * 256 + i] = vals[i]
		}
	}
	return out
}

// exlr8_tiles_out_major decodes a run of tiles stored [k16][col16] into
// (rows, cols) row-major f32 (gate/up halves, dense output-side entries).
pub fn exlr8_tiles_out_major(raw []u8, k4 int, rows int, cols int, cb Exlr8Codebook) ![]f32 {
	if rows <= 0 || cols <= 0 || rows % 16 != 0 || cols % 16 != 0 {
		return error('EXLR8: tiles_out_major dims ${rows}x${cols} must be positive multiples of 16')
	}
	ktiles := rows / 16
	ntiles := cols / 16
	tb := exlr8_tile_bytes(k4)
	total_elems := u64(rows) * u64(cols)
	if total_elems > u64(0x7fffffff) {
		return error('EXLR8: tiles_out_major dims ${rows}x${cols} exceed INT_MAX')
	}
	expected_bytes := u64(ktiles) * u64(ntiles) * u64(tb)
	if u64(raw.len) != expected_bytes {
		return error('EXLR8: tiles_out_major bytes ${raw.len} != ${expected_bytes}')
	}
	vals := exlr8_decode_tiles(raw, k4, cb)!
	mut out := []f32{len: int(total_elems)}
	for kt in 0 .. ktiles {
		for nt in 0 .. ntiles {
			base := (kt * ntiles + nt) * 256
			for rr in 0 .. 16 {
				for cc in 0 .. 16 {
					out[(kt * 16 + rr) * cols + nt * 16 + cc] = vals[base + rr * 16 + cc]
				}
			}
		}
	}
	return out
}

// exlr8_tiles_in_major decodes a run of tiles stored [b][r=0..7][c=0..7] into
// (128, cols) row-major f32 (down halves, dense input-side entries).
pub fn exlr8_tiles_in_major(raw []u8, k4 int, cols int, cb Exlr8Codebook) ![]f32 {
	if cols <= 0 || cols % 128 != 0 {
		return error('EXLR8: tiles_in_major cols ${cols} must be a positive multiple of 128')
	}
	blocks := cols / 128
	tb := exlr8_tile_bytes(k4)
	total_elems := u64(128) * u64(cols)
	if total_elems > u64(0x7fffffff) {
		return error('EXLR8: tiles_in_major cols ${cols} exceeds INT_MAX')
	}
	expected_bytes := u64(blocks) * u64(64) * u64(tb)
	if u64(raw.len) != expected_bytes {
		return error('EXLR8: tiles_in_major bytes ${raw.len} != ${expected_bytes}')
	}
	vals := exlr8_decode_tiles(raw, k4, cb)!
	mut out := []f32{len: int(total_elems)}
	for b in 0 .. blocks {
		for r in 0 .. 8 {
			for c in 0 .. 8 {
				base := (b * 64 + r * 8 + c) * 256
				for rr in 0 .. 16 {
					for cc in 0 .. 16 {
						out[(r * 16 + rr) * cols + b * 128 + c * 16 + cc] = vals[base + rr * 16 + cc]
					}
				}
			}
		}
	}
	return out
}

// -------------------------------------------------------------- Hadamard

// exlr8_fwht_128 applies the 1/sqrt(128)-scaled Sylvester Hadamard transform
// (equivalent to Hb @ v) in place to a 128-element block.
pub fn exlr8_fwht_128(mut v []f32) ! {
	if v.len != 128 {
		return error('EXLR8: fwht_128 requires 128 elements, got ${v.len}')
	}
	mut h := 1
	for h < 128 {
		for i := 0; i < 128; i += h * 2 {
			for j in 0 .. h {
				u := v[i + j]
				w := v[i + j + h]
				v[i + j] = u + w
				v[i + j + h] = u - w
			}
		}
		h <<= 1
	}
	for i in 0 .. 128 {
		v[i] *= exlr8_inv_sqrt128
	}
}

// exlr8_reconstruct_f32 computes W (in, out) = diag(suh) Hb T Hb diag(svh)
// from a decoded (in, out) trellis matrix T and side vectors.
pub fn exlr8_reconstruct_f32(t []f32, k_dim int, n_dim int, suh []f32, svh []f32) ![]f32 {
	if k_dim <= 0 || n_dim <= 0 || k_dim % 128 != 0 || n_dim % 128 != 0 {
		return error('EXLR8: reconstruct dims ${k_dim}x${n_dim} must be positive multiples of 128')
	}
	total_elems := u64(k_dim) * u64(n_dim)
	if total_elems > u64(0x7fffffff) || u64(t.len) != total_elems {
		return error('EXLR8: reconstruct tensor length ${t.len} != ${total_elems}')
	}
	if suh.len != k_dim {
		return error('EXLR8: reconstruct suh length ${suh.len} != ${k_dim}')
	}
	if svh.len != n_dim {
		return error('EXLR8: reconstruct svh length ${svh.len} != ${n_dim}')
	}
	mut w := t.clone()
	mut vec := []f32{len: 128}
	// Left: had @ T on each 128-row block, then multiply by suh.
	for kb in 0 .. k_dim / 128 {
		for c in 0 .. n_dim {
			for p in 0 .. 128 {
				vec[p] = w[(kb * 128 + p) * n_dim + c]
			}
			exlr8_fwht_128(mut vec)!
			for p in 0 .. 128 {
				w[(kb * 128 + p) * n_dim + c] = vec[p] * suh[kb * 128 + p]
			}
		}
	}
	// Right: each 128-column block of every row times had, then multiply by svh.
	for r in 0 .. k_dim {
		for nb in 0 .. n_dim / 128 {
			for c in 0 .. 128 {
				vec[c] = w[r * n_dim + nb * 128 + c]
			}
			exlr8_fwht_128(mut vec)!
			for c in 0 .. 128 {
				w[r * n_dim + nb * 128 + c] = vec[c] * svh[nb * 128 + c]
			}
		}
	}
	return w
}

// exlr8_transpose_f32 converts row-major (rows, cols) to (cols, rows).
pub fn exlr8_transpose_f32(w []f32, rows int, cols int) ![]f32 {
	if rows <= 0 || cols <= 0 {
		return error('EXLR8: transpose shape mismatch (${rows}x${cols}, len ${w.len})')
	}
	total_elems := u64(rows) * u64(cols)
	if total_elems > u64(0x7fffffff) || u64(w.len) != total_elems {
		return error('EXLR8: transpose shape mismatch (${rows}x${cols}, len ${w.len})')
	}
	mut out := []f32{len: int(total_elems)}
	for r in 0 .. rows {
		for c in 0 .. cols {
			out[c * rows + r] = w[r * cols + c]
		}
	}
	return out
}

// exlr8_side_signs_block builds suh/svh from hidden-side signs and per-128
// block scales: value[i] = signs[i] * block_scales[i/128].
pub fn exlr8_side_signs_block(signs []i8, block_scales []f32, channels int) ![]f32 {
	if channels <= 0 || channels % 128 != 0 {
		return error('EXLR8: side vector channels ${channels} must be a positive multiple of 128')
	}
	if signs.len != channels {
		return error('EXLR8: signs length ${signs.len} != ${channels}')
	}
	if block_scales.len != channels / 128 {
		return error('EXLR8: block scale length ${block_scales.len} != ${channels / 128}')
	}
	mut out := []f32{len: channels}
	for i in 0 .. channels {
		s := signs[i]
		if s != 1 && s != -1 {
			return error('EXLR8: sign at index ${i} is ${s}, expected -1 or +1')
		}
		out[i] = f32(s) * block_scales[i / 128]
	}
	return out
}


// exlr8_dense_to_f16_bits converts decoded f32 values to fp16 bits (RNE).
pub fn exlr8_dense_to_f16_bits(vals []f32) []u16 {
	mut out := []u16{len: vals.len}
	for i, v in vals {
		out[i] = fitq.fitq_f32_to_f16_bits(v)
	}
	return out
}

// ------------------------------------------------------------ native stores

pub fn exlr8_e8m0_to_f32(b u8) f32 {
	// E8M0: 0xff is NaN, 0x00 is 2^-127 (min fp32 subnormal), e in 1..254 is
	// 2^(e-127). Mirrors the CUDA kernel's e8m0_to_f32 bit construction.
	if b == 255 {
		return math.f32_from_bits(u32(0x7fc00000))
	}
	if b == 0 {
		return math.f32_from_bits(u32(0x00400000))
	}
	return math.f32_from_bits(u32(b) << 23)
}

pub fn exlr8_e2m1_to_f32(nibble u8) f32 {
	table := [f32(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]!
	mag := table[int(nibble & 0x07)]
	return if (nibble & 0x08) != 0 { -mag } else { mag }
}

pub struct Exlr8NativeSplit {
pub:
	codes       []u8
	scales      []u8
	code_rows   int
	code_cols   int
	scale_rows  int
	scale_cols  int
}

// exlr8_split_native splits one native unit's bytes into HF-orientation
// (out, in) codes and E8M0 scales. For gate/up: (128, H); for down: (H, 128).
pub fn exlr8_split_native(raw []u8, store string, proj string, h int) !Exlr8NativeSplit {
	if h <= 0 || h % 128 != 0 {
		return error('EXLR8: native store H=${h} must be a positive multiple of 128')
	}
	if proj != 'gate' && proj != 'up' && proj != 'down' {
		return error('EXLR8: native store projection "${proj}" is invalid')
	}
	mut per_byte := 1
	mut so := 1
	mut si := 1
	if store == exlr8_native_mxfp4 {
		per_byte = 2
		so = 1
		si = 32
	} else if store == exlr8_native_fp8b32 {
		per_byte = 1
		so = 32
		si = 32
	} else {
		return error('EXLR8: unknown native store "${store}"')
	}
	mut cr := 128
	mut cc := h / per_byte
	mut sr := 128 / so
	mut sc := h / si
	if proj == 'down' {
		cr = h
		cc = 128 / per_byte
		sr = h / so
		sc = 128 / si
	}
	if cr <= 0 || cc <= 0 || sr <= 0 || sc <= 0 {
		return error('EXLR8: invalid native unit dims for ${store} ${proj}')
	}
	codes_len_u64 := u64(cr) * u64(cc)
	scales_len_u64 := u64(sr) * u64(sc)
	if codes_len_u64 > u64(0x7fffffff) || scales_len_u64 > u64(0x7fffffff) - codes_len_u64 {
		return error('EXLR8: native ${store} ${proj} unit bytes exceed INT_MAX')
	}
	total_len_u64 := codes_len_u64 + scales_len_u64
	if u64(raw.len) != total_len_u64 {
		return error('EXLR8: native ${store} ${proj} unit bytes ${raw.len} != ${total_len_u64}')
	}
	codes_len := int(codes_len_u64)
	return Exlr8NativeSplit{
		codes:      raw[..codes_len]
		scales:     raw[codes_len..]
		code_rows:  cr
		code_cols:  cc
		scale_rows: sr
		scale_cols: sc
	}
}

// exlr8_validate_native_unit_bytes fail-closed rejects E4M3 NaN codes
// (0x7f/0xff) and E8M0 NaN scale bytes (0xff) before GPU or CPU native decode.
pub fn exlr8_validate_native_unit_bytes(raw []u8, store string, proj string, h int) ! {
	sp := exlr8_split_native(raw, store, proj, h)!
	if store == exlr8_native_fp8b32 {
		for code in sp.codes {
			if code == u8(0x7f) || code == u8(0xff) {
				return error('EXLR8: native ${store} ${proj} E4M3 NaN byte 0x${code:02x}')
			}
		}
	}
	for sc in sp.scales {
		if sc == u8(0xff) {
			return error('EXLR8: native ${store} ${proj} E8M0 NaN scale byte 0xff')
		}
	}
}

// exlr8_decode_native_unit decodes one native unit into f32 (out, in) row-major
// (gate/up: 128 x H; down: H x 128).
pub fn exlr8_decode_native_unit(raw []u8, store string, proj string, h int) ![]f32 {
	sp := exlr8_split_native(raw, store, proj, h)!
	so := if store == exlr8_native_mxfp4 { 1 } else { 32 }
	si := 32
	in_dim_u64 := u64(sp.code_cols) * u64(if store == exlr8_native_mxfp4 { 2 } else { 1 })
	total_u64 := u64(sp.code_rows) * in_dim_u64
	if in_dim_u64 > u64(0x7fffffff) || total_u64 > u64(0x7fffffff) {
		return error('EXLR8: native ${store} ${proj} decoded size exceeds INT_MAX')
	}
	in_dim := int(in_dim_u64)
	mut out := []f32{len: int(total_u64)}
	for r in 0 .. sp.code_rows {
		for c in 0 .. in_dim {
			mut v := f32(0.0)
			if store == exlr8_native_mxfp4 {
				b := sp.codes[r * sp.code_cols + c / 2]
				nib := if (c & 1) == 0 { b & 0x0f } else { (b >> 4) & 0x0f }
				v = exlr8_e2m1_to_f32(nib)
			} else {
				code := sp.codes[r * sp.code_cols + c]
				if code == u8(0x7f) || code == u8(0xff) {
					return error('EXLR8: native ${store} ${proj} E4M3 NaN byte 0x${code:02x}')
				}
				v = exlr8_e4m3_bits_to_f32(code)
			}
			sc := sp.scales[(r / so) * sp.scale_cols + c / si]
			if sc == u8(0xff) {
				return error('EXLR8: native ${store} ${proj} E8M0 NaN scale byte 0xff')
			}
			out[r * in_dim + c] = v * exlr8_e8m0_to_f32(sc)
		}
	}
	return out
}
