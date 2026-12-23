// Scope: EXLR8 E4M3 rounding edges and EXL3 safetensors -> .q4bin translation lifecycle.
// Targets: exlr8_round_e4m3, translate_exl3_to_q4bin, loader.open_q4bin_image,
//          loader.read_q4bin_tensor_o_direct, loader.q4bin_version.
// Invariants & Bounds: RNE ties-to-even over the full E4M3 grid, subnormal grid 2^-9, saturation +-448
//   (including +-Inf saturation to +-448), NaN passthrough, signed zero (Law 33); q4bin 2D BF16 / non-2D F32,
//   4KiB alignment, CRC32C + SHA-256 manifest, deterministic repeatable fingerprints, atomic overwrite, fail-closed errors.
// Roofline: O(tensors * elements) host conversion; O(1) extra per tensor + output bytes; no GPU kernels.
module weight_reader

import encoding.binary
import loader
import math
import os

struct E4Q4RawEntry {
	name  string
	dtype string
	shape []int
	bytes []u8
}

struct E4Q4GridPoint {
	value  f32
	parity int
}

fn e4q4_write_raw_safetensors(path string, entries []E4Q4RawEntry) {
	mut offset := u64(0)
	mut parts := []string{cap: entries.len}
	for e in entries {
		mut shape_strs := []string{cap: e.shape.len}
		for d in e.shape {
			shape_strs << d.str()
		}
		blen := u64(e.bytes.len)
		parts << '"${e.name}":{"dtype":"${e.dtype}","shape":[${shape_strs.join(',')}],"data_offsets":[${offset},${offset + blen}]}'
		offset += blen
	}
	hdr_bytes := '{${parts.join(',')}}'.bytes()
	mut f := os.create(path) or { panic(err) }
	defer {
		f.close()
	}
	mut len_buf := []u8{len: 8}
	binary.little_endian_put_u64(mut len_buf, u64(hdr_bytes.len))
	f.write(len_buf) or { panic(err) }
	f.write(hdr_bytes) or { panic(err) }
	for e in entries {
		if e.bytes.len > 0 {
			f.write(e.bytes) or { panic(err) }
		}
	}
}

fn e4q4_encode_f32_le(vals []f32) []u8 {
	mut out := []u8{len: vals.len * 4}
	for i, v in vals {
		bits := math.f32_bits(v)
		out[i * 4 + 0] = u8(bits & 0xff)
		out[i * 4 + 1] = u8((bits >> 8) & 0xff)
		out[i * 4 + 2] = u8((bits >> 16) & 0xff)
		out[i * 4 + 3] = u8((bits >> 24) & 0xff)
	}
	return out
}

fn e4q4_pow2(k int) f32 {
	mut v := f32(1.0)
	if k >= 0 {
		for _ in 0 .. k {
			v *= f32(2.0)
		}
	} else {
		for _ in 0 .. (-k) {
			v *= f32(0.5)
		}
	}
	return v
}

// Independent E4M3FN decode of every finite positive encoding (1 sign, 4 exp bias 7,
// 3 mantissa, max normal 448). Excludes the 0x7F NaN encoding. Sorted ascending.
fn e4q4_e4m3_grid() []E4Q4GridPoint {
	mut grid := []E4Q4GridPoint{}
	grid << E4Q4GridPoint{
		value:  f32(0.0)
		parity: 0
	}
	for enc in 1 .. 128 {
		exp := (enc >> 3) & 0xF
		mant := enc & 0x7
		if exp == 15 && mant == 7 {
			continue
		}
		mut v := f32(0.0)
		if exp == 0 {
			v = f32(mant) * e4q4_pow2(-9)
		} else {
			v = (f32(8 + mant) / f32(8.0)) * e4q4_pow2(exp - 7)
		}
		grid << E4Q4GridPoint{
			value:  v
			parity: mant & 1
		}
	}
	grid.sort(a.value < b.value)
	return grid
}

fn e4q4_apply_sign(sign u32, mag f32) f32 {
	return math.f32_from_bits(sign | math.f32_bits(mag))
}

// Independent nearest-even E4M3 quantizer over the explicit grid table.
fn e4q4_oracle_e4m3(v f32, grid []E4Q4GridPoint) f32 {
	bits := math.f32_bits(v)
	sign := bits & u32(0x80000000)
	exp := int((bits >> 23) & u32(0xff))
	if exp == 255 {
		if (bits & u32(0x7fffff)) != 0 {
			return v
		}
		return e4q4_apply_sign(sign, grid[grid.len - 1].value)
	}
	if exp == 0 {
		return math.f32_from_bits(sign)
	}
	x := math.abs(v)
	max_val := grid[grid.len - 1].value
	if x >= max_val {
		return e4q4_apply_sign(sign, max_val)
	}
	mut lo := grid[0]
	mut hi := grid[grid.len - 1]
	for i in 0 .. grid.len - 1 {
		if x >= grid[i].value && x <= grid[i + 1].value {
			lo = grid[i]
			hi = grid[i + 1]
			break
		}
	}
	mut mag := f32(0.0)
	if x == lo.value {
		mag = lo.value
	} else if x == hi.value {
		mag = hi.value
	} else {
		dl := f64(x) - f64(lo.value)
		dh := f64(hi.value) - f64(x)
		if dl < dh {
			mag = lo.value
		} else if dh < dl {
			mag = hi.value
		} else {
			mag = if (lo.parity & 1) == 0 { lo.value } else { hi.value }
		}
	}
	return e4q4_apply_sign(sign, mag)
}

fn e4q4_bf16_bits(v f32) u16 {
	bits := math.f32_bits(v)
	return u16((bits + u32(0x7fff) + ((bits >> 16) & u32(1))) >> 16)
}

fn e4q4_encode_f32_bf16_le(vals []f32) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		bf := e4q4_bf16_bits(v)
		out[i * 2] = u8(bf & 0xff)
		out[i * 2 + 1] = u8((bf >> 8) & 0xff)
	}
	return out
}

fn test_exlr8_round_e4m3_grid_midpoints_and_saturation() {
	grid := e4q4_e4m3_grid()
	assert grid.len == 127 // 128 positive codes minus the single 0x7F NaN encoding.
	// Grid sanity: every positive finite E4M3 value snaps to itself exactly, positive and negative.
	for gp in grid {
		mag_f32 := gp.value
		got_pos := exlr8_round_e4m3(mag_f32)
		assert math.f32_bits(got_pos) == math.f32_bits(mag_f32)
		neg_f32 := e4q4_apply_sign(u32(0x80000000), mag_f32)
		got_neg := exlr8_round_e4m3(neg_f32)
		assert math.f32_bits(got_neg) == math.f32_bits(neg_f32)
		// Oracle agrees on grid points too.
		assert math.f32_bits(exlr8_round_e4m3(mag_f32)) == math.f32_bits(e4q4_oracle_e4m3(mag_f32,
			grid))
	}
	// Every midpoint between adjacent grid points rounds to the even-parity endpoint.
	for i in 0 .. grid.len - 1 {
		lo := grid[i]
		hi := grid[i + 1]
		mid := f32((f64(lo.value) + f64(hi.value)) * 0.5)
		want := if (lo.parity & 1) == 0 { lo.value } else { hi.value }
		got_pos := exlr8_round_e4m3(mid)
		assert math.f32_bits(got_pos) == math.f32_bits(want)
		neg_mid := e4q4_apply_sign(u32(0x80000000), mid)
		neg_want := e4q4_apply_sign(u32(0x80000000), want)
		got_neg := exlr8_round_e4m3(neg_mid)
		assert math.f32_bits(got_neg) == math.f32_bits(neg_want)
		// Oracle parity at the exact midpoint.
		assert math.f32_bits(exlr8_round_e4m3(mid)) == math.f32_bits(e4q4_oracle_e4m3(mid,
			grid))
	}

	// Specific rounding edges (values computed from the E4M3 grid specification).
	assert math.f32_bits(exlr8_round_e4m3(f32(0.0))) == u32(0)
	assert math.f32_bits(exlr8_round_e4m3(f32(-0.0))) == u32(0x80000000)
	// Subnormals: 2^-10 ties between 0 (even) and 1*2^-9 -> 0.
	assert math.f32_bits(exlr8_round_e4m3(f32(0.0009765625))) == u32(0)
	// 1.5*2^-9 ties between 1 (odd) and 2 (even) -> 2*2^-9 = 0.00390625.
	assert exlr8_round_e4m3(f32(0.0029296875)) == f32(0.00390625)
	// 2.5*2^-9 ties between 2 (even) and 3 (odd) -> 2*2^-9.
	assert exlr8_round_e4m3(f32(0.0048828125)) == f32(0.00390625)
	// 7.5*2^-9 ties between max subnormal 7 (odd) and min normal 8 (even) -> 2^-6.
	assert exlr8_round_e4m3(f32(0.0146484375)) == f32(0.015625)
	assert exlr8_round_e4m3(f32(0.015625)) == f32(0.015625)
	// Normal mantissa ties at 1.x: 1.0625 -> 1.0 (mant 0 even), 1.1875 -> 1.25 (mant 2 even).
	assert exlr8_round_e4m3(f32(1.0625)) == f32(1.0)
	assert exlr8_round_e4m3(f32(1.1875)) == f32(1.25)
	assert exlr8_round_e4m3(f32(-1.0625)) == f32(-1.0)
	assert exlr8_round_e4m3(f32(-1.1875)) == f32(-1.25)
	// Saturation at +-448 for values at/above the last representable grid point and overflow.
	assert exlr8_round_e4m3(f32(448.0)) == f32(448.0)
	assert exlr8_round_e4m3(f32(448.0)) == f32(448.0)
	assert exlr8_round_e4m3(f32(449.0)) == f32(448.0)
	assert exlr8_round_e4m3(f32(456.0)) == f32(448.0)
	assert exlr8_round_e4m3(f32(464.0)) == f32(448.0)
	assert exlr8_round_e4m3(f32(465.0)) == f32(448.0)
	assert exlr8_round_e4m3(f32(480.0)) == f32(448.0)
	assert exlr8_round_e4m3(f32(1000.0)) == f32(448.0)
	assert exlr8_round_e4m3(f32(-448.0)) == f32(-448.0)
	assert exlr8_round_e4m3(f32(-500.0)) == f32(-448.0)
	assert exlr8_round_e4m3(f32(3.4028234663852886e38)) == f32(448.0)
	assert exlr8_round_e4m3(f32(-3.4028234663852886e38)) == f32(-448.0)
	// Tiny f32 subnormal flushes to signed zero (far below half of 2^-9).
	tiny := math.f32_from_bits(u32(1))
	assert math.f32_bits(exlr8_round_e4m3(tiny)) == u32(0)
	neg_tiny := math.f32_from_bits(u32(0x80000001))
	assert math.f32_bits(exlr8_round_e4m3(neg_tiny)) == u32(0x80000000)
	// NaN is preserved as a fail-closed sentinel; +-Inf saturates to +-448.0 (E4M3FN).
	nan_v := f32(math.nan())
	assert math.is_nan(exlr8_round_e4m3(nan_v))
	pos_inf := f32(math.inf(1))
	neg_inf := f32(math.inf(-1))
	assert exlr8_round_e4m3(pos_inf) == f32(448.0)
	assert exlr8_round_e4m3(neg_inf) == f32(-448.0)
	assert math.f32_bits(exlr8_round_e4m3(pos_inf)) == math.f32_bits(e4q4_oracle_e4m3(pos_inf, grid))
	assert math.f32_bits(exlr8_round_e4m3(neg_inf)) == math.f32_bits(e4q4_oracle_e4m3(neg_inf, grid))
	// State masking (16-bit for scalar, 20-bit for pair) and fail-closed NaN on unknown codebook.
	assert math.f32_bits(exlr8_decode_scalar(u32(0x1234), 6)) == math.f32_bits(exlr8_decode_scalar(u32(0xabcd1234), 6))
	assert math.f32_bits(exlr8_decode_scalar(u32(0x1234), 7)) == math.f32_bits(exlr8_decode_scalar(u32(0xabcd1234), 7))
	p_lo := exlr8_decode_pair(u32(0x54321), 8)
	p_hi := exlr8_decode_pair(u32(0xfff54321), 8)
	assert math.f32_bits(p_lo[0]) == math.f32_bits(p_hi[0]) && math.f32_bits(p_lo[1]) == math.f32_bits(p_hi[1])
	p9_lo := exlr8_decode_pair(u32(0x54321), 9)
	p9_hi := exlr8_decode_pair(u32(0xfff54321), 9)
	assert math.f32_bits(p9_lo[0]) == math.f32_bits(p9_hi[0]) && math.f32_bits(p9_lo[1]) == math.f32_bits(p9_hi[1])
	assert math.is_nan(exlr8_decode_scalar(u32(0x1234), 99))
	bad_pair := exlr8_decode_pair(u32(0x1234), 99)
	assert math.is_nan(bad_pair[0]) && math.is_nan(bad_pair[1])
}

fn test_exlr8_round_e4m3_deterministic_random_sweep() {
	grid := e4q4_e4m3_grid()
	mut state := u64(0x9e3779b97f4a7c15)
	mut tested := 0
	for _ in 0 .. 2500 {
		state ^= state << 13
		state ^= state >> 7
		state ^= state << 17
		bits := u32(state >> 32)
		exp := int((bits >> 23) & u32(0xff))
		if exp == 255 {
			continue
		}
		v := math.f32_from_bits(bits)
		got := exlr8_round_e4m3(v)
		want := e4q4_oracle_e4m3(v, grid)
		assert math.f32_bits(got) == math.f32_bits(want)
		assert !math.is_nan(got) && !math.is_inf(got, 0)
		tested++
	}
	assert tested > 2000
}

fn e4q4_trellis(n_bytes int) []u8 {
	mut raw := []u8{len: n_bytes}
	for i in 0 .. n_bytes {
		raw[i] = u8((i * 73 + 19) & 0xff)
	}
	return raw
}

fn e4q4_scale_vec(n int, base f32, step f32) []f32 {
	mut out := []f32{len: n}
	for i in 0 .. n {
		sign := if i % 2 == 0 { f32(1.0) } else { f32(-1.0) }
		out[i] = sign * (base + f32(i % 7) * step)
	}
	return out
}

fn test_translate_exl3_to_q4bin_lifecycle_and_manifest() {
	tmp := os.join_path(os.temp_dir(), 'es_wr_e4q4_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	k_dim := 128
	n_dim := 128
	trellis := e4q4_trellis((k_dim * n_dim * 2) / 8)
	suh := e4q4_scale_vec(k_dim, f32(0.5), f32(0.1))
	svh := e4q4_scale_vec(n_dim, f32(0.75), f32(0.05))
	plain_1d := [f32(1.0), f32(-2.0), f32(3.5)]
	// 2D plain values include BF16 RNE ties: 1+1/256 (round to even 1.0) and
	// 1+3/256 (round up to 1+2/128=1.015625).
	plain_2d := [f32(1.0), f32(1.00390625), f32(1.01171875), f32(-1.00390625)]
	plain_3d := [f32(1.0), f32(2.0), f32(3.0), f32(4.0)]

	in_path := os.join_path(tmp, 'in_exl3.safetensors')
	out1 := os.join_path(tmp, 'out1.q4bin')
	out2 := os.join_path(tmp, 'out2.q4bin')
	e4q4_write_raw_safetensors(in_path, [
		E4Q4RawEntry{
			name:  'plain_1d'
			dtype: 'F32'
			shape: [3]
			bytes: e4q4_encode_f32_le(plain_1d)
		},
		E4Q4RawEntry{
			name:  'plain_2d'
			dtype: 'F32'
			shape: [2, 2]
			bytes: e4q4_encode_f32_le(plain_2d)
		},
		E4Q4RawEntry{
			name:  'plain_3d'
			dtype: 'F32'
			shape: [2, 1, 2]
			bytes: e4q4_encode_f32_le(plain_3d)
		},
		E4Q4RawEntry{
			name:  'skip_i32'
			dtype: 'I32'
			shape: [1]
			bytes: [u8(7), 0, 0, 0]
		},
		E4Q4RawEntry{
			name:  'layer.0.mlp.suh'
			dtype: 'F32'
			shape: [k_dim]
			bytes: e4q4_encode_f32_le(suh)
		},
		E4Q4RawEntry{
			name:  'layer.0.mlp.svh'
			dtype: 'F32'
			shape: [n_dim]
			bytes: e4q4_encode_f32_le(svh)
		},
		E4Q4RawEntry{
			name:  'layer.0.mlp.trellis'
			dtype: 'U8'
			shape: [trellis.len]
			bytes: trellis
		},
		E4Q4RawEntry{
			name:  'layer.0.mlp.mcg'
			dtype: 'U8'
			shape: [4]
			bytes: [u8(1), 0, 0, 0]
		},
	])

	in_store := open_safetensors_store(in_path) or { panic(err) }
	expected_w := dequant_exl3_matrix(in_store, 'layer.0.mlp') or { panic(err) }
	assert expected_w.rows == 128 && expected_w.cols == 128

	// Pre-create a stale output file to prove atomic replacement leaves no stale tail or .tmp.
	e4q4_write_raw_safetensors(out1, [
		E4Q4RawEntry{
			name:  'stale'
			dtype: 'F32'
			shape: [1]
			bytes: e4q4_encode_f32_le([f32(9.0)])
		},
	])
	assert os.exists(out1)

	translate_exl3_to_q4bin(in_path, out1) or {
		assert false, 'translate_exl3_to_q4bin failed: ${err}'
		return
	}
	assert os.exists(out1)
	assert !os.exists('${out1}.tmp')
	manifest := loader.open_q4bin_image(out1) or {
		assert false, 'open_q4bin_image failed: ${err}'
		return
	}
	assert manifest.version == loader.q4bin_version
	assert manifest.alignment == loader.q4bin_align
	assert manifest.fingerprint_hex.len == 64
	assert manifest.entries.len == 4
	assert manifest.entry_order == ['layer.0.mlp.weight', 'plain_1d', 'plain_2d', 'plain_3d']
	assert manifest.total_bytes % loader.q4bin_align == 0

	// 2D plain + dequantized EXL3 are BF16; non-2D plain tensors stay F32.
	e_w := manifest.entries['layer.0.mlp.weight']
	assert e_w.dtype == 'BF16'
	assert e_w.shape == [i64(n_dim), i64(k_dim)]
	assert e_w.data_offset % loader.q4bin_align == 0
	e_1d := manifest.entries['plain_1d']
	assert e_1d.dtype == 'F32'
	assert e_1d.shape == [i64(3)]
	e_2d := manifest.entries['plain_2d']
	assert e_2d.dtype == 'BF16'
	assert e_2d.shape == [i64(2), i64(2)]
	e_3d := manifest.entries['plain_3d']
	assert e_3d.dtype == 'F32'
	assert e_3d.shape == [i64(2), i64(1), i64(2)]
	// Integer and EXL3 sidecar tensors are never emitted.
	for excluded in ['skip_i32', 'layer.0.mlp.trellis', 'layer.0.mlp.suh', 'layer.0.mlp.svh',
		'layer.0.mlp.mcg', 'stale'] {
		assert excluded !in manifest.entries
	}

	// F32 payloads are byte-exact little-endian.
	raw_1d := loader.read_q4bin_tensor_o_direct(manifest, 'plain_1d') or { panic(err) }
	assert raw_1d == e4q4_encode_f32_le(plain_1d)
	assert raw_1d.len == int(e_1d.length)
	raw_3d := loader.read_q4bin_tensor_o_direct(manifest, 'plain_3d') or { panic(err) }
	assert raw_3d == e4q4_encode_f32_le(plain_3d)
	assert raw_3d.len == int(e_3d.length)

	// 2D plain BF16 payload matches independent RNE conversion (including tie cases).
	raw_2d := loader.read_q4bin_tensor_o_direct(manifest, 'plain_2d') or { panic(err) }
	assert raw_2d == e4q4_encode_f32_bf16_le(plain_2d)
	assert raw_2d.len == int(e_2d.length)
	assert binary.little_endian_u16(raw_2d[0..2]) == u16(0x3f80)
	assert binary.little_endian_u16(raw_2d[2..4]) == u16(0x3f80)
	assert binary.little_endian_u16(raw_2d[4..6]) == u16(0x3f82)
	assert binary.little_endian_u16(raw_2d[6..8]) == u16(0xbf80)

	// EXL3 dequantized weight payload matches independent BF16 encoding of deep output.
	raw_w := loader.read_q4bin_tensor_o_direct(manifest, 'layer.0.mlp.weight') or { panic(err) }
	assert raw_w.len == n_dim * k_dim * 2
	mut w_energy := f64(0.0)
	for i in 0 .. n_dim * k_dim {
		got_bits := binary.little_endian_u16(raw_w[i * 2..i * 2 + 2])
		want_bits := e4q4_bf16_bits(expected_w.data[i])
		assert got_bits == want_bits
		w_energy += f64(expected_w.data[i]) * f64(expected_w.data[i])
	}
	assert w_energy > 0.0
	// CRC32C manifest field matches recomputed value for every tensor.
	for name, entry in manifest.entries {
		raw := loader.read_q4bin_tensor_o_direct(manifest, name) or { panic(err) }
		assert loader.q4bin_crc32c(raw) == entry.crc32c
	}

	// Second consecutive call is deterministic and independent of output path.
	translate_exl3_to_q4bin(in_path, out2) or {
		assert false, 'second translate_exl3_to_q4bin failed: ${err}'
		return
	}
	manifest2 := loader.open_q4bin_image(out2) or { panic(err) }
	assert manifest2.fingerprint_hex == manifest.fingerprint_hex
	assert manifest2.entry_order == manifest.entry_order
	assert manifest2.total_bytes == manifest.total_bytes
	for name in manifest.entry_order {
		b1 := loader.read_q4bin_tensor_o_direct(manifest, name) or { panic(err) }
		b2 := loader.read_q4bin_tensor_o_direct(manifest2, name) or { panic(err) }
		assert b1 == b2
	}

	// Overwrite with a different input model: stale entries must vanish completely.
	small_in := os.join_path(tmp, 'small.safetensors')
	e4q4_write_raw_safetensors(small_in, [
		E4Q4RawEntry{
			name:  'only_1d'
			dtype: 'F32'
			shape: [2]
			bytes: e4q4_encode_f32_le([f32(-7.0), f32(8.0)])
		},
	])
	translate_exl3_to_q4bin(small_in, out1) or {
		assert false, 'overwrite translate failed: ${err}'
		return
	}
	manifest3 := loader.open_q4bin_image(out1) or { panic(err) }
	assert manifest3.entry_order == ['only_1d']
	assert manifest3.entries.len == 1
	assert manifest3.fingerprint_hex != manifest.fingerprint_hex
	assert manifest3.total_bytes < manifest.total_bytes
	assert 'layer.0.mlp.weight' !in manifest3.entries
	raw_small := loader.read_q4bin_tensor_o_direct(manifest3, 'only_1d') or { panic(err) }
	assert raw_small == e4q4_encode_f32_le([f32(-7.0), f32(8.0)])
}

fn test_translate_exl3_to_q4bin_fail_closed_errors() {
	tmp := os.join_path(os.temp_dir(), 'es_wr_e4q4_err_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// Missing input file fails closed and creates no output.
	missing_in := os.join_path(tmp, 'missing.safetensors')
	out_err := os.join_path(tmp, 'out_err.q4bin')
	mut err_missing := ''
	translate_exl3_to_q4bin(missing_in, out_err) or { err_missing = err.msg() }
	assert err_missing.len > 0
	assert !os.exists(out_err)
	assert !os.exists(out_err + '.tmp')

	// Valid input but empty output path rejects before writing.
	valid_in := os.join_path(tmp, 'valid.safetensors')
	e4q4_write_raw_safetensors(valid_in, [
		E4Q4RawEntry{
			name:  'plain'
			dtype: 'F32'
			shape: [1]
			bytes: e4q4_encode_f32_le([f32(1.0)])
		},
	])
	mut err_path := ''
	translate_exl3_to_q4bin(valid_in, '') or { err_path = err.msg() }
	assert err_path.contains('non-empty path')

	// Input containing only non-float tensors produces zero output tensors -> fail closed.
	no_float_in := os.join_path(tmp, 'no_float.safetensors')
	e4q4_write_raw_safetensors(no_float_in, [
		E4Q4RawEntry{
			name:  'only_i32'
			dtype: 'I32'
			shape: [2]
			bytes: [u8(1), 0, 0, 0, 2, 0, 0, 0]
		},
	])
	out_no_float := os.join_path(tmp, 'out_no_float.q4bin')
	mut err_no_float := ''
	translate_exl3_to_q4bin(no_float_in, out_no_float) or { err_no_float = err.msg() }
	assert err_no_float.contains('at least one tensor')
	assert !os.exists(out_no_float)

	// Non-128-aligned EXL3 stem fails closed without creating output or temp file.
	bad_dim_in := os.join_path(tmp, 'bad_dim.safetensors')
	e4q4_write_raw_safetensors(bad_dim_in, [
		E4Q4RawEntry{
			name:  'bad.suh'
			dtype: 'F32'
			shape: [64]
			bytes: e4q4_encode_f32_le([]f32{len: 64, init: f32(1.0)})
		},
		E4Q4RawEntry{
			name:  'bad.svh'
			dtype: 'F32'
			shape: [64]
			bytes: e4q4_encode_f32_le([]f32{len: 64, init: f32(1.0)})
		},
		E4Q4RawEntry{
			name:  'bad.trellis'
			dtype: 'U8'
			shape: [1024]
			bytes: []u8{len: 1024}
		},
	])
	out_bad_dim := os.join_path(tmp, 'out_bad_dim.q4bin')
	mut err_bad_dim := ''
	translate_exl3_to_q4bin(bad_dim_in, out_bad_dim) or { err_bad_dim = err.msg() }
	assert err_bad_dim.contains('divisible by 128')
	assert !os.exists(out_bad_dim)
	assert !os.exists(out_bad_dim + '.tmp')

	// Misaligned trellis byte count fails closed.
	bad_size_in := os.join_path(tmp, 'bad_size.safetensors')
	e4q4_write_raw_safetensors(bad_size_in, [
		E4Q4RawEntry{
			name:  'bs.suh'
			dtype: 'F32'
			shape: [128]
			bytes: e4q4_encode_f32_le([]f32{len: 128, init: f32(1.0)})
		},
		E4Q4RawEntry{
			name:  'bs.svh'
			dtype: 'F32'
			shape: [128]
			bytes: e4q4_encode_f32_le([]f32{len: 128, init: f32(1.0)})
		},
		E4Q4RawEntry{
			name:  'bs.trellis'
			dtype: 'U8'
			shape: [17]
			bytes: []u8{len: 17}
		},
	])
	out_bad_size := os.join_path(tmp, 'out_bad_size.q4bin')
	mut err_bad_size := ''
	translate_exl3_to_q4bin(bad_size_in, out_bad_size) or { err_bad_size = err.msg() }
	assert err_bad_size.contains('divisible by')
	assert !os.exists(out_bad_size)
	assert !os.exists(out_bad_size + '.tmp')
}
