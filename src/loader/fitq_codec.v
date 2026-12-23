module loader

// FITQ v1.0 codec (FORMAT.md §5-§7, container version 1, meta.snapshot "1.0").
// Normative decoding ported from the C99 reference decoder in FORMAT.md §6.6 and the
// independent reader2 implementation. Every decode is exact for the stored bits;
// rotation/inverse-rotation follows §7 in fp64 with a single final rounding to fp32.

import math

@[inline]
fn fitq_add32(a u32, b u32) u32 {
	return u32(u64(a) + u64(b))
}

@[inline]
fn fitq_mul32(a u32, b u32) u32 {
	return u32(u64(a) * u64(b))
}

@[inline]
fn fitq_mask32(n int) u32 {
	if n >= 32 {
		return u32(0xFFFFFFFF)
	}
	if n <= 0 {
		return u32(0)
	}
	return (u32(1) << u32(n)) - u32(1)
}

pub enum FitqCode {
	t2
	t2p5
	t3
	t3p5
	t4
	t5
	t6
}

pub enum FitqKind {
	packed
	plain8
	int8row
	packedrow
	exact
	signs
}

pub struct FitqCodeSpec {
pub:
	name   string
	bits   f64
	v      int
	l      int
	ks     int
	w      int
	c256   int
	ks_c   int
	f_bits int
	is_q2  bool
	sc     u32
	delta  u32
}

pub fn fitq_code_spec(code FitqCode) FitqCodeSpec {
	return match code {
		.t2 { FitqCodeSpec{ name: 't2', bits: 2.0, v: 4, l: 32, ks: 8, w: 16, c256: 32347 } }
		.t2p5 { FitqCodeSpec{ name: 't2p5', bits: 2.5, v: 4, l: 32, ks: 10, w: 20, c256: 32347 } }
		.t3 { FitqCodeSpec{ name: 't3', bits: 3.0, v: 4, l: 32, ks: 12, w: 24, c256: 32347 } }
		.t3p5 {
			FitqCodeSpec{
				name: 't3p5', bits: 3.5, v: 4, l: 24, ks: 14, w: 28, c256: 5376, ks_c: 6, f_bits: 2,
				is_q2: true, sc: 1, delta: 4
			}
		}
		.t4 {
			FitqCodeSpec{
				name: 't4', bits: 4.0, v: 4, l: 32, ks: 16, w: 32, c256: 7296, ks_c: 8, f_bits: 2,
				is_q2: false, sc: 1, delta: 4
			}
		}
		.t5 {
			FitqCodeSpec{
				name: 't5', bits: 5.0, v: 4, l: 32, ks: 20, w: 40, c256: 29312, ks_c: 8, f_bits: 3,
				is_q2: false, sc: 4, delta: 7
			}
		}
		.t6 {
			FitqCodeSpec{
				name: 't6', bits: 6.0, v: 4, l: 32, ks: 24, w: 48, c256: 28800, ks_c: 8, f_bits: 4,
				is_q2: false, sc: 4, delta: 3
			}
		}
	}
}

pub fn fitq_code_from_name(name string) !FitqCode {
	return match name {
		't2' { FitqCode.t2 }
		't2p5' { FitqCode.t2p5 }
		't3' { FitqCode.t3 }
		't3p5' { FitqCode.t3p5 }
		't4' { FitqCode.t4 }
		't5' { FitqCode.t5 }
		't6' { FitqCode.t6 }
		else { return error('FITQ: unknown code type ${name}') }
	}
}

pub fn fitq_code_name(code FitqCode) string {
	return fitq_code_spec(code).name
}

pub fn fitq_kind_from_name(name string) !FitqKind {
	return match name {
		'packed' { FitqKind.packed }
		'plain8' { FitqKind.plain8 }
		'int8row' { FitqKind.int8row }
		'packedrow' { FitqKind.packedrow }
		'exact' { FitqKind.exact }
		'signs' { FitqKind.signs }
		else { return error('FITQ: unknown storage kind ${name}') }
	}
}

pub fn fitq_kind_name(kind FitqKind) string {
	return match kind {
		.packed { 'packed' }
		.plain8 { 'plain8' }
		.int8row { 'int8row' }
		.packedrow { 'packedrow' }
		.exact { 'exact' }
		.signs { 'signs' }
	}
}

pub fn fitq_code_centre(code FitqCode) f64 {
	return f64(fitq_code_spec(code).c256) / 256.0
}

pub fn fitq_code_ks(code FitqCode) int {
	return fitq_code_spec(code).ks
}

pub fn fitq_code_w(code FitqCode) int {
	return fitq_code_spec(code).w
}

// Words of one ring of nvals values (nvals a positive multiple of 32).
pub fn fitq_ring_words(nvals int, code FitqCode) int {
	spec := fitq_code_spec(code)
	n_steps := nvals / spec.v
	return (n_steps * spec.ks + 31) / 32
}

// §5.6 row stride S in u32 words: full 256-value pieces plus the tail piece.
pub fn fitq_row_words(d int, code FitqCode) int {
	spec := fitq_code_spec(code)
	nfull := d / 256
	r := d % 256
	mut tail := 0
	if r > 0 {
		n_steps := r / 4
		tail = (n_steps * spec.ks + 31) / 32
	}
	return nfull * spec.w + tail
}

// §5.6 / §6.3: nvals must be a positive multiple of 32 and every pad bit of the ring must be zero.
pub fn fitq_check_ring_pad_bits(code FitqCode, words []u32, nvals int) bool {
	if nvals <= 0 || (nvals & 31) != 0 {
		return false
	}
	spec := fitq_code_spec(code)
	n_steps := nvals / spec.v
	if spec.f_bits > 0 {
		b_c := n_steps * spec.ks_c
		w_c := (b_c + 31) / 32
		if words.len < w_c {
			return false
		}
		cpad := 32 * w_c - b_c
		if cpad > 0 && (words[w_c - 1] & fitq_mask32(cpad)) != 0 {
			return false
		}
		return true
	}
	b := n_steps * spec.ks
	nw := (b + 31) / 32
	if words.len < nw {
		return false
	}
	pad := 32 * nw - b
	if pad > 0 && (words[nw - 1] & fitq_mask32(pad)) != 0 {
		return false
	}
	return true
}

// Extract `count` (1..=32) MSB-first bits starting at stream bit `start` (0 <= start, start+count <= B).
// Stream bit x is bit 31-(x mod 32) of word x/32 (most significant bit first).
fn fitq_bits_msb(words []u32, start int, count int) u32 {
	if count <= 0 {
		return u32(0)
	}
	wi := start >> 5
	off := start & 31
	if off + count <= 32 {
		return (words[wi] >> u32(32 - off - count)) & fitq_mask32(count)
	}
	first := 32 - off
	hi := words[wi] & fitq_mask32(first)
	rem := count - first
	lo := words[wi + 1] >> u32(32 - rem)
	return (hi << u32(rem)) | lo
}

// §6.1: L-bit state window ending just before stream bit e, circular modulo B bits, oldest MSB, newest LSB.
fn fitq_stream_window(words []u32, b_bits int, e i64, l int) u32 {
	mut start := (e - i64(l)) % i64(b_bits)
	if start < 0 {
		start += i64(b_bits)
	}
	si := int(start)
	avail := b_bits - si
	first := if l < avail { l } else { avail }
	hi := fitq_bits_msb(words, si, first)
	rem := l - first
	if rem <= 0 {
		return hi
	}
	lo := fitq_bits_msb(words, 0, rem)
	return (hi << u32(rem)) | lo
}

fn fitq_word_syav(x u32, t int) u32 {
	k := [u32(0x229C08B7), 0x1721C301, 0x1CBE79B1, 0xEF93FDED]!
	r1 := fitq_mul32(x, k[t & 3])
	return fitq_add32(fitq_mul32(r1 & u32(0x87878787), u32(0x11)), r1)
}

const fitq_k0 = [u32(0xA4B0A0D3), 0x56A38BFB, 0x67BC822D, 0xED744423]!
const fitq_k1 = [u32(0xCA260199), 0xE0A3BAE7, 0x30541CA5, 0x6764AA37]!

fn fitq_coarse_q2(x u32, phase int) u32 {
	a := fitq_mul32(x, fitq_k0[phase & 3])
	return fitq_add32(a & u32(0x0F0F0F0F), (a >> 4) & u32(0x0F0F0F0F))
}

fn fitq_coarse_q3(x u32, phase int) u32 {
	a := fitq_mul32(x, fitq_k0[phase & 3])
	b := fitq_mul32(x, fitq_k1[phase & 3])
	return fitq_add32(fitq_add32(a & u32(0x0F0F0F0F), (a >> 4) & u32(0x0F0F0F0F)), b & u32(0x0F0F0F0F))
}

fn fitq_fine_word(wf []u32, t int, f_bits int) u32 {
	if f_bits == 2 {
		return (wf[t >> 2] >> u32(2 * (t & 3))) & u32(0x03030303)
	}
	if f_bits == 3 {
		g := t >> 3
		s := t & 7
		u0 := wf[3 * g]
		u1 := wf[3 * g + 1]
		u2 := wf[3 * g + 2]
		return match s {
			0 { u0 & u32(0x07070707) }
			1 { (u0 >> 3) & u32(0x07070707) }
			2 { u1 & u32(0x07070707) }
			3 { (u1 >> 3) & u32(0x07070707) }
			4 { u2 & u32(0x07070707) }
			5 { (u2 >> 3) & u32(0x07070707) }
			6 { ((u0 >> 6) & u32(0x03030303)) | ((u1 >> 4) & u32(0x04040404)) }
			else { ((u1 >> 7) & u32(0x01010101)) | ((u2 >> 5) & u32(0x06060606)) }
		}
	}
	if f_bits == 4 {
		u := wf[t >> 1]
		return if (t & 1) == 1 { (u >> 4) & u32(0x0F0F0F0F) } else { u & u32(0x0F0F0F0F) }
	}
	return u32(0)
}

// Decode one ring of nvals values (nvals a positive multiple of 32; 256 for a 16x16 tile).
// Returns q[nvals], each 0..255, in ring order.
pub fn fitq_decode_ring(code FitqCode, words []u32, nvals int) ![]u8 {
	if nvals <= 0 || (nvals & 31) != 0 {
		return error('FITQ ring: nvals ${nvals} is not a positive multiple of 32')
	}
	spec := fitq_code_spec(code)
	want_words := fitq_ring_words(nvals, code)
	if words.len != want_words {
		return error('FITQ ring: ${spec.name} ring of ${nvals} values needs ${want_words} words, got ${words.len}')
	}
	if !fitq_check_ring_pad_bits(code, words, nvals) {
		return error('FITQ ring: non-zero pad bits in ${spec.name} ring of ${nvals} values')
	}
	n_steps := nvals / spec.v
	mut out := []u8{len: nvals}
	if spec.f_bits > 0 {
		b_c := n_steps * spec.ks_c
		w_c := (b_c + 31) / 32
		coarse := words[..w_c]
		wf := words[w_c..]
		for t in 0 .. n_steps {
			x := fitq_stream_window(coarse, b_c, i64((t + 1) * spec.ks_c), spec.l)
			cv := if spec.is_q2 { fitq_coarse_q2(x, t) } else { fitq_coarse_q3(x, t) }
			fv := fitq_fine_word(wf, t, spec.f_bits)
			r := fitq_add32(fitq_mul32(spec.sc, cv), fitq_mul32(spec.delta, fv))
			for v in 0 .. spec.v {
				out[spec.v * t + v] = u8((r >> u32(8 * v)) & u32(0xFF))
			}
		}
		return out
	}
	b := n_steps * spec.ks
	for t in 0 .. n_steps {
		r := fitq_word_syav(fitq_stream_window(words, b, i64((t + 1) * spec.ks), spec.l), t)
		for v in 0 .. spec.v {
			out[spec.v * t + v] = u8((r >> u32(8 * v)) & u32(0xFF))
		}
	}
	return out
}

// §6.7: rotated-basis weight of one value: ((q - c) * unit) * s_row, left to right in fp32.
pub fn fitq_packed_weight(code FitqCode, q u8, unit f32, s_row_bits u16) f32 {
	c := f32(fitq_code_spec(code).c256) / f32(256.0)
	v0 := f32(q) - c
	v1 := v0 * unit
	return v1 * fitq_f16_to_f32(s_row_bits)
}

// plain8 / int8row value: fl32(fl32(scale) * fl32(u - 128)).
pub fn fitq_u8_to_weight(u u8, scale f32) f32 {
	return scale * f32(int(u) - 128)
}

// fp16 bits -> fp32 (exact, subnormals included; matches the C99 reference).
pub fn fitq_f16_to_f32(h u16) f32 {
	s := u32(h >> 15) << 31
	e := u32((h >> 10) & 31)
	m := u32(h & 1023)
	mut f := u32(0)
	if e == 31 {
		f = s | u32(0x7F800000) | (m << 13)
	} else if e != 0 {
		f = s | ((e + 112) << 23) | (m << 13)
	} else if m == 0 {
		f = s
	} else {
		mut ee := u32(113)
		mut mm := m
		for (mm & 1024) == 0 {
			mm <<= 1
			ee--
		}
		f = s | (ee << 23) | ((mm & 1023) << 13)
	}
	return math.f32_from_bits(f)
}

// fp32 -> fp16 bits with IEEE round-to-nearest-even (inf/NaN preserved).
pub fn fitq_f32_to_f16_bits(v f32) u16 {
	u := math.f32_bits(v)
	sign := u16((u >> 16) & 0x8000)
	exp := int((u >> 23) & 0xFF)
	mant := u & u32(0x7FFFFF)
	if exp == 0xFF {
		if mant != 0 {
			return sign | u16(0x7E00) | u16(mant >> 13)
		}
		return sign | u16(0x7C00)
	}
	mut e := exp - 127
	if e > 15 {
		return sign | u16(0x7C00) // overflow to infinity (RNE)
	}
	if e >= -14 {
		m := mant >> 13
		rem := mant & u32(0x1FFF)
		half := u32(0x1000)
		mut h := u16(m)
		if rem > half || (rem == half && (m & 1) == 1) {
			h++
		}
		if h == 0x0400 {
			// mantissa rounded up into the next exponent
			e++
			if e > 15 {
				return sign | u16(0x7C00)
			}
			h = 0
		}
		return sign | u16((e + 15) << 10) | h
	}
	// Subnormal (or underflow to zero): shift the full significand right.
	shift := -14 - e
	full := mant | u32(0x800000)
	// Need to drop (13 + shift) bits with RNE.
	drop := 13 + shift
	if drop > 31 {
		// magnitude far below half the smallest subnormal
		return sign
	}
	m := full >> u32(drop)
	rem_mask := fitq_mask32(drop)
	rem := full & rem_mask
	half := u32(1) << u32(drop - 1)
	mut h := u16(m)
	if rem > half || (rem == half && (m & 1) == 1) {
		h++
	}
	if h >= 0x0400 {
		// rounded up to the smallest normal
		return sign | u16(0x0400)
	}
	return sign | h
}

pub fn fitq_bf16_from_f32(v f32) u16 {
	u := math.f32_bits(v)
	exp := (u >> 23) & u32(0xFF)
	mant := u & u32(0x7FFFFF)
	if exp == 0xFF {
		if mant != 0 {
			return u16((u >> 16) | u32(0x0040))
		}
		return u16(u >> 16)
	}
	lsb := (u >> 16) & u32(1)
	rounded := fitq_add32(fitq_add32(u, u32(0x7FFF)), lsb)
	return u16(rounded >> 16)
}

pub fn fitq_bf16_to_f32(bits u16) f32 {
	return math.f32_from_bits(u32(bits) << 16)
}

// §5.4 exact dtypes. Returns item size and whether known.
pub fn fitq_exact_item_size(dtype string) !int {
	return match dtype {
		'BOOL', 'U8', 'I8', 'F8_E4M3', 'F8_E5M2' { 1 }
		'U16', 'I16', 'F16', 'BF16' { 2 }
		'U32', 'I32', 'F32' { 4 }
		'U64', 'I64', 'F64' { 8 }
		else { return error('FITQ: unknown exact dtype ${dtype}') }
	}
}

fn fitq_f8_decode(v u8, ebits int, mbits int, bias int, e4m3 bool) f32 {
	sign_neg := (v & 0x80) != 0
	e := int((v >> u8(mbits)) & u8((1 << ebits) - 1))
	m := int(v & u8((1 << mbits) - 1))
	mut val := f64(0.0)
	if e4m3 && e == 15 && m == 7 {
		val = math.nan()
	} else if !e4m3 && e == 31 {
		val = if m == 0 { math.inf(1) } else { math.nan() }
	} else if e == 0 {
		val = f64(m) * math.pow(2.0, f64(1 - bias - mbits))
	} else {
		val = (1.0 + f64(m) / f64(1 << mbits)) * math.pow(2.0, f64(e - bias))
	}
	if sign_neg {
		val = -val
	}
	return f32(val)
}

pub fn fitq_fp8_e4m3_to_f32(v u8) f32 {
	return fitq_f8_decode(v, 4, 3, 7, true)
}

pub fn fitq_fp8_e5m2_to_f32(v u8) f32 {
	return fitq_f8_decode(v, 5, 2, 15, false)
}

fn fitq_u16_le(b []u8, off int) u16 {
	return u16(b[off]) | (u16(b[off + 1]) << 8)
}

fn fitq_u32_le(b []u8, off int) u32 {
	return u32(b[off]) | (u32(b[off + 1]) << 8) | (u32(b[off + 2]) << 16) | (u32(b[off + 3]) << 24)
}

fn fitq_u64_le(b []u8, off int) u64 {
	return u64(fitq_u32_le(b, off)) | (u64(fitq_u32_le(b, off + 4)) << 32)
}

// Decode raw exact-part bytes into fp32 values (RNE for narrower floats).
pub fn fitq_exact_to_f32(dtype string, raw []u8) ![]f32 {
	isz := fitq_exact_item_size(dtype)!
	if raw.len % isz != 0 {
		return error('FITQ exact: ${dtype} raw length ${raw.len} is not a multiple of item size ${isz}')
	}
	n := raw.len
	mut out := []f32{}
	match dtype {
		'BOOL', 'U8' {
			out = []f32{len: n}
			for i in 0 .. n {
				out[i] = f32(raw[i])
			}
		}
		'I8' {
			out = []f32{len: n}
			for i in 0 .. n {
				out[i] = f32(i8(raw[i]))
			}
		}
		'F8_E4M3' {
			out = []f32{len: n}
			for i in 0 .. n {
				out[i] = fitq_fp8_e4m3_to_f32(raw[i])
			}
		}
		'F8_E5M2' {
			out = []f32{len: n}
			for i in 0 .. n {
				out[i] = fitq_fp8_e5m2_to_f32(raw[i])
			}
		}
		'F16' {
			out = []f32{len: n / 2}
			for i in 0 .. n / 2 {
				out[i] = fitq_f16_to_f32(fitq_u16_le(raw, i * 2))
			}
		}
		'BF16' {
			out = []f32{len: n / 2}
			for i in 0 .. n / 2 {
				out[i] = fitq_bf16_to_f32(fitq_u16_le(raw, i * 2))
			}
		}
		'U16' {
			out = []f32{len: n / 2}
			for i in 0 .. n / 2 {
				out[i] = f32(fitq_u16_le(raw, i * 2))
			}
		}
		'I16' {
			out = []f32{len: n / 2}
			for i in 0 .. n / 2 {
				out[i] = f32(i16(fitq_u16_le(raw, i * 2)))
			}
		}
		'F32' {
			out = []f32{len: n / 4}
			for i in 0 .. n / 4 {
				out[i] = math.f32_from_bits(fitq_u32_le(raw, i * 4))
			}
		}
		'U32' {
			out = []f32{len: n / 4}
			for i in 0 .. n / 4 {
				out[i] = f32(fitq_u32_le(raw, i * 4))
			}
		}
		'I32' {
			out = []f32{len: n / 4}
			for i in 0 .. n / 4 {
				out[i] = f32(i32(fitq_u32_le(raw, i * 4)))
			}
		}
		'F64' {
			out = []f32{len: n / 8}
			for i in 0 .. n / 8 {
				bits := fitq_u64_le(raw, i * 8)
				out[i] = f32(f64_from_bits(bits))
			}
		}
		'U64' {
			out = []f32{len: n / 8}
			for i in 0 .. n / 8 {
				out[i] = f32(fitq_u64_le(raw, i * 8))
			}
		}
		'I64' {
			out = []f32{len: n / 8}
			for i in 0 .. n / 8 {
				out[i] = f32(i64(fitq_u64_le(raw, i * 8)))
			}
		}
		else {
			return error('FITQ: unknown exact dtype ${dtype}')
		}
	}
	return out
}

fn f64_from_bits(bits u64) f64 {
	// V provides math.f64_from_bits on current toolchains; keep a portable fallback path.
	return math.f64_from_bits(bits)
}

// --- §7 Rotation and signs ---

// Hadamard block H_b (Sylvester, orthonormal) on each consecutive block of `block` elements; fp64.
pub fn fitq_hadamard_f64(x []f64, block int) ![]f64 {
	if block < 1 || (block & (block - 1)) != 0 {
		return error('FITQ rotation: Hadamard block ${block} is not a power of two')
	}
	if x.len % block != 0 {
		return error('FITQ rotation: length ${x.len} not divisible by block ${block}')
	}
	mut y := x.clone()
	inv_sqrt := 1.0 / math.sqrt(f64(block))
	for base := 0; base < y.len; base += block {
		mut h := 1
		for h < block {
			for i := base; i < base + block; i += h * 2 {
				for j := i; j < i + h; j++ {
					a := y[j]
					b := y[j + h]
					y[j] = a + b
					y[j + h] = a - b
				}
			}
			h <<= 1
		}
		if block > 1 {
			for j := base; j < base + block; j++ {
				y[j] *= inv_sqrt
			}
		}
	}
	return y
}

fn fitq_sign_f64(signs []u8, i int) f64 {
	return if signs[i] != 0 { -1.0 } else { 1.0 }
}

// §7.1 forward input rotation R(x) = had_b(sign * x) in fp32 (signs first, then blocks).
pub fn fitq_rotate_vector(x []f32, block int, signs []u8) ![]f32 {
	if block < 1 || (block & (block - 1)) != 0 {
		return error('FITQ rotation: block ${block} is not a power of two')
	}
	if x.len % block != 0 {
		return error('FITQ rotation: length ${x.len} not divisible by block ${block}')
	}
	if signs.len != 0 && signs.len != x.len {
		return error('FITQ rotation: signs length ${signs.len} != vector length ${x.len}')
	}
	mut tmp := []f64{len: x.len}
	for i in 0 .. x.len {
		s := if signs.len == x.len { fitq_sign_f64(signs, i) } else { 1.0 }
		tmp[i] = f64(x[i]) * s
	}
	h := fitq_hadamard_f64(tmp, block)!
	mut out := []f32{len: x.len}
	for i in 0 .. x.len {
		out[i] = f32(h[i])
	}
	return out
}

// §7.1 inverse input rotation R^-1(y) = sign * had_b(y) in fp32.
pub fn fitq_inverse_rotate_vector(y []f32, block int, signs []u8) ![]f32 {
	if block < 1 || (block & (block - 1)) != 0 {
		return error('FITQ rotation: block ${block} is not a power of two')
	}
	if y.len % block != 0 {
		return error('FITQ rotation: length ${y.len} not divisible by block ${block}')
	}
	if signs.len != 0 && signs.len != y.len {
		return error('FITQ rotation: signs length ${signs.len} != vector length ${y.len}')
	}
	mut tmp := []f64{len: y.len}
	for i in 0 .. y.len {
		tmp[i] = f64(y[i])
	}
	h := fitq_hadamard_f64(tmp, block)!
	mut out := []f32{len: y.len}
	for i in 0 .. y.len {
		s := if signs.len == y.len { fitq_sign_f64(signs, i) } else { 1.0 }
		out[i] = f32(h[i] * s)
	}
	return out
}

// §7.2 / §7.4: W = diag(sign_out) * had_out * W~ * had_in * diag(sign_in) in fp64,
// rounded once to fp32. `rot` is [n, k] row-major in the rotated basis.
pub fn fitq_unrotate_matrix(rot []f32, n int, k int, rot_in int, sign_in []u8, rot_out int, sign_out []u8) ![]f32 {
	if n < 0 || k < 0 || rot.len != n * k {
		return error('FITQ rotation: matrix size ${n}x${k} does not match ${rot.len} values')
	}
	if rot_in < 1 || (rot_in & (rot_in - 1)) != 0 || k % rot_in != 0 {
		return error('FITQ rotation: rot_in ${rot_in} is not a power of two dividing K=${k}')
	}
	if rot_out < 1 || (rot_out & (rot_out - 1)) != 0 || n % rot_out != 0 {
		return error('FITQ rotation: rot_out ${rot_out} is not a power of two dividing N=${n}')
	}
	if rot_in > 1 && sign_in.len != k {
		return error('FITQ rotation: sign_in length ${sign_in.len} != K=${k}')
	}
	if rot_out > 1 && sign_out.len != n {
		return error('FITQ rotation: sign_out length ${sign_out.len} != N=${n}')
	}
	mut x := []f64{len: n * k}
	for i in 0 .. n * k {
		x[i] = f64(rot[i])
	}
	// Right multiply by had_in on each row, then by diag(sign_in).
	if rot_in > 1 {
		mut row := []f64{len: k}
		for r in 0 .. n {
			for c in 0 .. k {
				row[c] = x[r * k + c]
			}
			hrow := fitq_hadamard_f64(row, rot_in)!
			for c in 0 .. k {
				x[r * k + c] = hrow[c] * fitq_sign_f64(sign_in, c)
			}
		}
	}
	// Left multiply by had_out on each column block, then by diag(sign_out).
	if rot_out > 1 {
		mut col := []f64{len: rot_out}
		for c in 0 .. k {
			for r0 := 0; r0 < n; r0 += rot_out {
				for rr in 0 .. rot_out {
					col[rr] = x[(r0 + rr) * k + c]
				}
				hcol := fitq_hadamard_f64(col, rot_out)!
				for rr in 0 .. rot_out {
					x[(r0 + rr) * k + c] = hcol[rr] * fitq_sign_f64(sign_out, r0 + rr)
				}
			}
		}
	}
	mut out := []f32{len: n * k}
	for i in 0 .. n * k {
		out[i] = f32(x[i])
	}
	return out
}

// Sign bits of a signs/out_signs part (little-endian u32 words, bit i mod 32 of word i/32).
pub fn fitq_sign_bits(raw []u8, n int) ![]u8 {
	if n < 0 {
		return error('FITQ signs: negative count ${n}')
	}
	need := 4 * ((n + 31) / 32)
	if raw.len != need {
		return error('FITQ signs: ${n} bits need ${need} bytes, got ${raw.len}')
	}
	mut out := []u8{len: n}
	for i in 0 .. n {
		w := fitq_u32_le(raw, (i >> 5) * 4)
		out[i] = u8((w >> u32(i & 31)) & u32(1))
	}
	return out
}
