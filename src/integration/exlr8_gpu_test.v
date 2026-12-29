// GPU-vs-CPU independent-oracle tests for EXLR8 CUDA decode kernels:
// tile dequant (f32/f16), out/in-major tile placement, native-unit expert
// dequant (mxfp4/fp8b32, gate/up/down), poisoned-padding D2H canaries,
// fail-closed invalid arguments/streams, and decode_native_expert_gpu_f16
// native/non-native dispatch.
module integration

import cuda
import crypto.sha256
import json2
import loader.exlr8
import loader.manifest
import loader.runtime
import math
import os

fn eg_vectors_dir() string {
	return os.join_path(os.dir(@FILE), '..', 'loader', 'exlr8_vectors')
}

fn eg_jget(m map[string]json2.Any, key string) json2.Any {
	return m[key] or { panic('missing json key ${key}') }
}

fn eg_hex_bytes(s string) []u8 {
	assert s.len % 2 == 0
	mut out := []u8{len: s.len / 2}
	for i in 0 .. out.len {
		hi := eg_hex_nib(s[i * 2])
		lo := eg_hex_nib(s[i * 2 + 1])
		out[i] = u8((hi << 4) | lo)
	}
	return out
}

fn eg_hex_nib(c u8) int {
	if c >= u8(`0`) && c <= u8(`9`) {
		return int(c - u8(`0`))
	}
	if c >= u8(`a`) && c <= u8(`f`) {
		return int(c - u8(`a`)) + 10
	}
	if c >= u8(`A`) && c <= u8(`F`) {
		return int(c - u8(`A`)) + 10
	}
	panic('bad hex digit ${c}')
}

fn eg_hex_u32(s string) u32 {
	b := eg_hex_bytes(s)
	assert b.len == 4
	return (u32(b[0]) << 24) | (u32(b[1]) << 16) | (u32(b[2]) << 8) | u32(b[3])
}

fn eg_f32le(lo []f32) []u8 {
	mut out := []u8{cap: lo.len * 4}
	for v in lo {
		b := math.f32_bits(v)
		out << u8(b & 0xff)
		out << u8((b >> 8) & 0xff)
		out << u8((b >> 16) & 0xff)
		out << u8((b >> 24) & 0xff)
	}
	return out
}

fn eg_is_nan_bits(b u16) bool {
	return (b & 0x7fff) > 0x7c00
}

fn eg_f32_to_f16_bits(x f32) u16 {
	u := math.f32_bits(x)
	sign := u16((u >> 16) & 0x8000)
	exp := int((u >> 23) & 0xff)
	mant := u & 0x007fffff
	if exp == 0xff {
		if mant != 0 {
			return sign | u16(0x7e00)
		}
		return sign | u16(0x7c00)
	}
	mut e := exp - 127 + 15
	if e >= 31 {
		return sign | u16(0x7c00)
	}
	if e <= 0 {
		shift := 14 - e
		if shift >= 32 {
			return sign
		}
		m := mant | 0x00800000
		mut h := m >> u32(shift)
		rem := m & ((u32(1) << u32(shift)) - 1)
		half_way := u32(1) << u32(shift - 1)
		if rem > half_way || (rem == half_way && (h & 1) == 1) {
			h++
		}
		if h >= 0x400 {
			return sign | u16(0x0400)
		}
		return sign | u16(h)
	}
	mut h := mant >> 13
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
		h++
	}
	if h >= 0x400 {
		h = 0
		e++
	}
	if e >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(u32(e) << 10) | u16(h)
}

// Independent placement permutation (FORMAT.md 8x16 tile layout) so the GPU
// stream-order result is checked at placed positions without calling the decoder.
fn eg_perm_index(j int) int {
	t := j / 8
	i := j % 8
	r0 := 2 * (t % 4)
	c0 := t / 4
	row_off := if i % 4 == 0 {
		0
	} else if i % 4 == 1 {
		1
	} else if i % 4 == 2 {
		8
	} else {
		9
	}
	col_off := if i >= 4 { 8 } else { 0 }
	return (r0 + row_off) * 16 + (c0 + col_off)
}

fn eg_cb_id(cb exlr8.Exlr8Codebook) int {
	return match cb {
		.mcg { 6 }
		.mul1 { 7 }
		.pmcgx { 8 }
		.pmul1x { 9 }
		.q7x { 10 }
		.mcg_f16 { 11 }
		.mul1_f16 { 12 }
		.pmcgx_f16 { 13 }
		.pmul1x_f16 { 14 }
	}
}

fn eg_bits_code(k4 int, cb exlr8.Exlr8Codebook) int {
	if exlr8.exlr8_codebook_is_quad(cb) {
		return 200 + k4
	}
	if exlr8.exlr8_codebook_is_pair(cb) {
		return 100 + k4 / 2
	}
	return k4 / 4
}

fn eg_e2m1(nib u8) f32 {
	mag := [f32(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][int(nib & 7)]
	return if (nib & 8) != 0 { -mag } else { mag }
}

fn eg_e8m0(b u8) f32 {
	if b == 0xff {
		return math.f32_from_bits(0x7fc00000)
	}
	if b == 0 {
		return math.f32_from_bits(0x00400000)
	}
	return math.f32_from_bits(u32(b) << 23)
}

fn eg_e4m3(b u8) f32 {
	sign := if (b & 0x80) != 0 { f32(-1.0) } else { f32(1.0) }
	exp := int((b >> 3) & 0x0f)
	mant := int(b & 0x07)
	if exp == 15 && mant == 7 {
		return math.f32_from_bits(if sign < 0 { 0xffc00000 } else { 0x7fc00000 })
	}
	if exp == 0 {
		return sign * f32(mant) * f32(1.0 / 512.0)
	}
	return sign * f32(f64(1.0) + f64(mant) / 8.0) * f32(math.pow(2.0, f64(exp - 7)))
}

// Independent native-unit oracle: 32-channel E8M0 scale blocks, out block 1
// for mxfp4 and 32 for fp8b32, gate/up (128,hidden) and down (hidden,128).
fn eg_native_expected(raw []u8, store int, proj int, hidden int) []u16 {
	per_byte := if store == 0 { 2 } else { 1 }
	out_dim := if proj == 2 { hidden } else { 128 }
	in_dim := if proj == 2 { 128 } else { hidden }
	code_cols := in_dim / per_byte
	scale_block_rows := if store == 0 { 1 } else { 32 }
	scale_cols := in_dim / 32
	codes_len := out_dim * code_cols
	scales_len := (out_dim / scale_block_rows) * scale_cols
	assert raw.len == codes_len + scales_len, 'oracle raw len ${raw.len} != ${codes_len + scales_len}'
	mut out := []u16{len: out_dim * in_dim}
	for r in 0 .. out_dim {
		for c in 0 .. in_dim {
			v := if store == 0 {
				b := raw[r * code_cols + c / 2]
				nib := if (c & 1) == 0 { b & 0x0f } else { (b >> 4) & 0x0f }
				eg_e2m1(nib)
			} else {
				eg_e4m3(raw[r * code_cols + c])
			}
			sc := raw[codes_len + (r / scale_block_rows) * scale_cols + c / 32]
			out[r * in_dim + c] = eg_f32_to_f16_bits(v * eg_e8m0(sc))
		}
	}
	return out
}

fn eg_native_raw(store int, proj int, hidden int, salt int) []u8 {
	per_byte := if store == 0 { 2 } else { 1 }
	out_dim := if proj == 2 { hidden } else { 128 }
	in_dim := if proj == 2 { 128 } else { hidden }
	code_cols := in_dim / per_byte
	scale_block_rows := if store == 0 { 1 } else { 32 }
	scale_cols := in_dim / 32
	codes_len := out_dim * code_cols
	scales_len := (out_dim / scale_block_rows) * scale_cols
	mut raw := []u8{len: codes_len + scales_len}
	for i in 0 .. codes_len {
		mut b := u8((i * 37 + salt * 11 + 5) & 0xff)
		// Avoid E4M3 NaN encodings (0x7f / 0xff) in valid finite fixtures.
		if store == 1 && (b == u8(0x7f) || b == u8(0xff)) {
			b = u8(b - 1)
		}
		raw[i] = b
	}
	for i in 0 .. scales_len {
		// Finite E8M0 scales (no 0xff NaN); includes subnormal/edge scales below.
		raw[codes_len + i] = u8(((i * 13 + salt * 7) % 120) + 100)
	}
	if scales_len >= 4 {
		raw[codes_len] = 0
		raw[codes_len + 1] = 127
		raw[codes_len + 2] = 140
		raw[codes_len + 3] = 1
	}
	return raw
}

fn eg_h2d(d voidptr, host voidptr, bytes u64) ! {
	rc := cuda.memcpy_sync(d, host, bytes, cuda.cuda_memcpy_host_to_device)
	assert rc == 0, 'H2D memcpy failed rc=${rc}'
}

fn eg_d2h(host voidptr, d voidptr, bytes u64) ! {
	rc := cuda.memcpy_sync(host, d, bytes, cuda.cuda_memcpy_device_to_host)
	assert rc == 0, 'D2H memcpy failed rc=${rc}'
}

fn eg_check_f16_bits(got []u16, want []u16, label string) {
	assert got.len == want.len, '${label}: len ${got.len} != ${want.len}'
	for i in 0 .. got.len {
		if eg_is_nan_bits(want[i]) {
			assert eg_is_nan_bits(got[i]),
				'${label}[${i}]: expected NaN got 0x${got[i]:04x}'
		} else {
			assert got[i] == want[i],
				'${label}[${i}]: got 0x${got[i]:04x} want 0x${want[i]:04x}'
		}
	}
}

fn test_exlr8_gpu_tile_vectors_and_f16_parity() ! {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU is required'
	assert exlr8.exlr8_gpu_available()
	stream := cuda.Stream(unsafe { nil })
	root := json2.decode[json2.Any](os.read_file(os.join_path(eg_vectors_dir(), 'EXPECTED.json'))!)!.as_map()
	codec := eg_jget(root, 'codec').as_map()
	tvs := eg_jget(codec, 'tile_vectors').as_array()
	assert tvs.len == 39
	for vi, tv_any in tvs {
		tv := tv_any.as_map()
		raw := eg_hex_bytes(eg_jget(tv, 'raw_hex').str())
		k := int(eg_jget(tv, 'k').f64() * 4.0)
		cb := exlr8.exlr8_codebook_from_name(eg_jget(tv, 'codebook').str())!
		label := 'tile[${vi}] ${eg_jget(tv, 'codebook').str()} k=${k}'
		gpu := exlr8.exlr8_gpu_tile_dequant_f32(raw, k, cb, stream)!
		assert gpu.len == 256, '${label}: gpu len ${gpu.len}'
		// Decode fresh manifest width/format check: tile_bytes must be 8*k.
		assert raw.len == 8 * k, '${label}: raw len ${raw.len}'
		// CPU vs GPU in stream order.
		cpu := exlr8.exlr8_decode_tiles_stream(raw, k, cb)!
		assert cpu.len == gpu.len
		for i in 0 .. cpu.len {
			a := math.f32_bits(cpu[i])
			b := math.f32_bits(gpu[i])
			if (a & 0x7fffffff) > 0x7f800000 {
				assert (b & 0x7fffffff) > 0x7f800000,
					'${label}[${i}]: cpu NaN gpu 0x${b:08x}'
			} else {
				assert a == b, '${label}[${i}]: cpu 0x${a:08x} gpu 0x${b:08x}'
			}
		}
		// Place using an independent permutation and match upstream golden bits.
		mut placed := []f32{len: 256}
		for j in 0 .. 256 {
			placed[eg_perm_index(j)] = gpu[j]
		}
		prod_placed := exlr8.exlr8_decode_tiles(raw, k, cb)!
		for i in 0 .. 256 {
			if math.is_nan(f64(prod_placed[i])) {
				assert math.is_nan(f64(placed[i])), '${label} placed NaN mismatch'
			} else {
				assert math.f32_bits(prod_placed[i]) == math.f32_bits(placed[i]),
					'${label} placed[${i}] ${math.f32_bits(placed[i]):08x} != prod ${math.f32_bits(prod_placed[i]):08x}'
			}
		}
		got_sha := sha256.sum(eg_f32le(placed)).hex()
		want_sha := eg_jget(tv, 'sha256_f32le').str()
		assert got_sha == want_sha, '${label}: sha ${got_sha} != ${want_sha}'
		first := eg_jget(tv, 'first16_f32_hex').as_array()
		for i in 0 .. first.len {
			got_bits := math.f32_bits(placed[i])
			want_bits := eg_hex_u32(first[i].str())
			assert got_bits == want_bits,
				'${label}[${i}]: placed 0x${got_bits:08x} != golden 0x${want_bits:08x}'
		}
		// f16 wrapper must be the RNE f16 encoding of the f32 stream result.
		gpu_f16 := exlr8.exlr8_gpu_tile_dequant_f16(raw, k, cb, stream)!
		assert gpu_f16.len == 256
		mut want_f16 := []u16{len: 256}
		for j in 0 .. 256 {
			want_f16[j] = eg_f32_to_f16_bits(gpu[j])
		}
		eg_check_f16_bits(gpu_f16, want_f16, '${label} f16')
	}

	// Poisoned-padding canary through the direct FFI kernel with D2H readback:
	// input trailer stays untouched and all 256 outputs are overwritten.
	raw := eg_hex_bytes(eg_jget(tvs[0].as_map(), 'raw_hex').str())
	cb := exlr8.exlr8_codebook_from_name(eg_jget(tvs[0].as_map(), 'codebook').str())!
	k := int(eg_jget(tvs[0].as_map(), 'k').f64() * 4.0)
	cpu := exlr8.exlr8_decode_tiles_stream(raw, k, cb)!
	mut in_host := raw.clone()
	for _ in 0 .. 64 {
		in_host << u8(0xA5)
	}
	mut out_poison := []f32{len: 256}
	for i in 0 .. 256 {
		out_poison[i] = math.f32_from_bits(0x7fc00000)
	}
	d_in := cuda.malloc_device(u64(in_host.len))!
	d_out := cuda.malloc_device(u64(256 * 4))!
	defer {
		cuda.free_device(d_in)
		cuda.free_device(d_out)
	}
	eg_h2d(d_in, in_host.data, u64(in_host.len))!
	eg_h2d(d_out, out_poison.data, u64(256 * 4))!
	mut rc := cuda.exlr8_tile_dequant_f32(d_in, 1, eg_bits_code(k, cb), eg_cb_id(cb), 1.0, d_out, stream)
	assert rc == cuda.es_ok, 'ffi tile f32 rc=${rc}'
	mut in_back := []u8{len: in_host.len}
	mut out_back := []f32{len: 256}
	eg_d2h(in_back.data, d_in, u64(in_host.len))!
	eg_d2h(out_back.data, d_out, u64(256 * 4))!
	for i in 0 .. raw.len {
		assert in_back[i] == raw[i], 'ffi input byte ${i} modified'
	}
	for i in raw.len .. in_back.len {
		assert in_back[i] == u8(0xA5), 'ffi input padding byte ${i} modified: 0x${in_back[i]:02x}'
	}
	for i in 0 .. 256 {
		b_cpu := math.f32_bits(cpu[i])
		b_gpu := math.f32_bits(out_back[i])
		if (b_cpu & 0x7fffffff) > 0x7f800000 {
			assert (b_gpu & 0x7fffffff) > 0x7f800000, 'ffi NaN mismatch ${i}'
		} else {
			assert b_cpu == b_gpu, 'ffi output[${i}] 0x${b_gpu:08x} != cpu 0x${b_cpu:08x}'
		}
	}
}

fn test_exlr8_gpu_tiles_major_parity_and_fail_closed() ! {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU is required'
	stream := cuda.Stream(unsafe { nil })
	// Deterministic 4-tile raw for mcg k4=4: tile_bytes = 32.
	mut raw := []u8{len: 4 * 32}
	for i in 0 .. raw.len {
		raw[i] = u8((i * 29 + 7) & 0xff)
	}
	gpu_out := exlr8.exlr8_gpu_tiles_out_major(raw, 4, 32, 32, .mcg)!
	cpu_out := exlr8.exlr8_tiles_out_major(raw, 4, 32, 32, .mcg)!
	assert gpu_out.len == cpu_out.len
	for i in 0 .. cpu_out.len {
		assert math.f32_bits(gpu_out[i]) == math.f32_bits(cpu_out[i]),
			'tiles_out_major[${i}] mismatch'
	}
	// in_major: 128 rows x 128 cols = 64 tiles (2048 bytes for k4=4).
	mut raw_in := []u8{len: 64 * 32}
	for i in 0 .. raw_in.len {
		raw_in[i] = u8((i * 53 + 11) & 0xff)
	}
	gpu_in := exlr8.exlr8_gpu_tiles_in_major(raw_in, 4, 128, .mcg)!
	cpu_in := exlr8.exlr8_tiles_in_major(raw_in, 4, 128, .mcg)!
	assert gpu_in.len == cpu_in.len
	for i in 0 .. cpu_in.len {
		assert math.f32_bits(gpu_in[i]) == math.f32_bits(cpu_in[i]),
			'tiles_in_major[${i}] mismatch'
	}
	// High-level wrapper fail-closed cases.
	mut failed := false
	exlr8.exlr8_gpu_tile_dequant_f32([]u8{}, 4, .mcg, stream) or { failed = true }
	assert failed, 'empty raw must fail'
	failed = false
	exlr8.exlr8_gpu_tile_dequant_f32([]u8{len: 31}, 4, .mcg, stream) or { failed = true }
	assert failed, 'raw length not multiple of tile bytes must fail'
	failed = false
	exlr8.exlr8_gpu_tile_dequant_f32(raw, 3, .mcg, stream) or { failed = true }
	assert failed, 'non-positive/odd tile width must fail'
	failed = false
	exlr8.exlr8_gpu_tile_dequant_f32(raw, 6, .q7x, stream) or { failed = true }
	assert failed, 'q7x invalid width must fail'
	failed = false
	exlr8.exlr8_gpu_tile_dequant_f32(raw, 3, .mcg, stream) or { failed = true }
	assert failed, 'codebook/width mismatch must fail'
	failed = false
	exlr8.exlr8_gpu_tiles_out_major(raw, 4, 0, 32, .mcg) or { failed = true }
	assert failed, 'zero rows must fail'
	failed = false
	exlr8.exlr8_gpu_tiles_out_major(raw[..raw.len - 1], 4, 32, 32, .mcg) or { failed = true }
	assert failed, 'out_major raw length mismatch must fail'
	failed = false
	exlr8.exlr8_gpu_tiles_in_major(raw_in, 4, 64, .mcg) or { failed = true }
	assert failed, 'in_major cols not multiple of 128 must fail'


	// Direct FFI argument validation: null pointers, bad tile math, bad codebook.
	d_in := cuda.malloc_device(u64(raw.len))!
	d_out := cuda.malloc_device(u64(4 * 256 * 4))!
	defer {
		cuda.free_device(d_in)
		cuda.free_device(d_out)
	}
	eg_h2d(d_in, raw.data, u64(raw.len))!
	mut rc := cuda.exlr8_tile_dequant_f32(voidptr(unsafe { nil }), 4, 1, 6, 1.0, d_out, stream)
	assert rc == cuda.es_err_invalid_arg, 'null trellis rc=${rc}'
	rc = cuda.exlr8_tile_dequant_f32(d_in, 4, 1, 6, 1.0, voidptr(unsafe { nil }), stream)
	assert rc == cuda.es_err_invalid_arg, 'null out rc=${rc}'
	rc = cuda.exlr8_tile_dequant_f32(d_in, 0, 1, 6, 1.0, d_out, stream)
	assert rc == cuda.es_err_invalid_arg, 'num_tiles 0 rc=${rc}'
	rc = cuda.exlr8_tile_dequant_f32(d_in, -2, 1, 6, 1.0, d_out, stream)
	assert rc == cuda.es_err_invalid_arg, 'negative num_tiles rc=${rc}'
	rc = cuda.exlr8_tile_dequant_f32(d_in, 4, 0, 6, 1.0, d_out, stream)
	assert rc == cuda.es_err_invalid_arg, 'bits_code 0 rc=${rc}'
	rc = cuda.exlr8_tile_dequant_f32(d_in, 4, 1, 5, 1.0, d_out, stream)
	assert rc == cuda.es_err_invalid_arg, 'bad codebook id rc=${rc}'
	rc = cuda.exlr8_tile_dequant_f16(d_in, 4, 1, 6, voidptr(unsafe { nil }), 1.0, voidptr(unsafe { nil }), stream)
	assert rc == cuda.es_err_invalid_arg, 'f16 null out rc=${rc}'
}

fn test_exlr8_gpu_native_unit_oracle_poison_parity() ! {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU is required'
	stream := cuda.Stream(unsafe { nil })
	store_names := ['mxfp4', 'fp8b32']
	for si in 0 .. 2 {
		for proj in 0 .. 3 {
			for hidden in [128, 256] {
				raw := eg_native_raw(si, proj, hidden, si * 10 + proj * 3 + hidden)
				label := '${store_names[si]} proj=${proj} hidden=${hidden}'
				out_dim := if proj == 2 { hidden } else { 128 }
				in_dim := if proj == 2 { 128 } else { hidden }
				got := exlr8.exlr8_gpu_native_unit_dequant_f16(raw, si, proj, hidden, stream)!
				want := eg_native_expected(raw, si, proj, hidden)
				eg_check_f16_bits(got, want, label)
				// CPU parity (CPU is separately validated against the same oracle).
				pname := if proj == 0 { 'gate' } else if proj == 1 { 'up' } else { 'down' }
				cpu_f32 := exlr8.exlr8_decode_native_unit(raw, store_names[si], pname, hidden)!
				mut cpu_f16 := []u16{len: cpu_f32.len}
				for i in 0 .. cpu_f32.len {
					cpu_f16[i] = eg_f32_to_f16_bits(cpu_f32[i])
				}
				eg_check_f16_bits(cpu_f16, want, '${label} cpu')
				assert got.len == out_dim * in_dim
			}
		}
	}

	// Poisoned-padding D2H canary through the direct FFI native kernel.
	raw := eg_native_raw(0, 0, 128, 42)
	want := eg_native_expected(raw, 0, 0, 128)
	mut in_host := raw.clone()
	for _ in 0 .. 64 {
		in_host << u8(0x5A)
	}
	mut out_poison := []u16{len: 128 * 128}
	for i in 0 .. out_poison.len {
		out_poison[i] = u16(0x7e00)
	}
	d_in := cuda.malloc_device(u64(in_host.len))!
	d_out := cuda.malloc_device(u64(out_poison.len * 2))!
	defer {
		cuda.free_device(d_in)
		cuda.free_device(d_out)
	}
	eg_h2d(d_in, in_host.data, u64(in_host.len))!
	eg_h2d(d_out, out_poison.data, u64(out_poison.len * 2))!
	mut rc := cuda.exlr8_native_unit_dequant_f16(d_in, 0, 0, 128, d_out, stream)
	assert rc == cuda.es_ok, 'ffi native rc=${rc}'
	mut in_back := []u8{len: in_host.len}
	mut out_back := []u16{len: out_poison.len}
	eg_d2h(in_back.data, d_in, u64(in_host.len))!
	eg_d2h(out_back.data, d_out, u64(out_back.len * 2))!
	for i in 0 .. raw.len {
		assert in_back[i] == raw[i], 'native ffi input byte ${i} modified'
	}
	for i in raw.len .. in_back.len {
		assert in_back[i] == u8(0x5A), 'native ffi padding byte ${i} modified: 0x${in_back[i]:02x}'
	}
	eg_check_f16_bits(out_back, want, 'native ffi poisoned')

	// Fail-closed NaN byte rejection for native stores (E8M0 0xff and E4M3 0x7f/0xff).
	mut bad_scale := raw.clone()
	bad_scale[bad_scale.len - 1] = u8(0xff)
	mut nan_rejected := false
	exlr8.exlr8_decode_native_unit(bad_scale, 'mxfp4', 'gate', 128) or { nan_rejected = true }
	assert nan_rejected, 'E8M0 0xff scale byte must be rejected'
	nan_rejected = false
	exlr8.exlr8_validate_native_unit_bytes(bad_scale, 'mxfp4', 'gate', 128) or { nan_rejected = true }
	assert nan_rejected, 'GPU validator must reject E8M0 0xff scale byte'
	mut bad_fp8 := eg_native_raw(1, 0, 128, 7)
	bad_fp8[0] = u8(0x7f)
	nan_rejected = false
	exlr8.exlr8_decode_native_unit(bad_fp8, 'fp8b32', 'gate', 128) or { nan_rejected = true }
	assert nan_rejected, 'E4M3 0x7f NaN code byte must be rejected'
	nan_rejected = false
	exlr8.exlr8_validate_native_unit_bytes(bad_fp8, 'fp8b32', 'gate', 128) or { nan_rejected = true }
	assert nan_rejected, 'GPU validator must reject E4M3 0x7f NaN code byte'

	// High-level wrapper validation and invalid stream.
	mut failed := false
	exlr8.exlr8_gpu_native_unit_dequant_f16(raw, 2, 0, 128, stream) or { failed = true }
	assert failed, 'invalid store must fail'
	failed = false
	exlr8.exlr8_gpu_native_unit_dequant_f16(raw, 0, 3, 128, stream) or { failed = true }
	assert failed, 'invalid projection must fail'
	failed = false
	exlr8.exlr8_gpu_native_unit_dequant_f16(raw, 0, 0, 100, stream) or { failed = true }
	assert failed, 'hidden not multiple of 128 must fail'
	failed = false
	exlr8.exlr8_gpu_native_unit_dequant_f16([]u8{}, 0, 0, 128, stream) or { failed = true }
	assert failed, 'empty unit bytes must fail'
	failed = false
	exlr8.exlr8_gpu_native_unit_dequant_f16(raw[..raw.len - 1], 0, 0, 128, stream) or { failed = true }
	assert failed, 'short unit bytes must fail'

	// Direct FFI validation: null pointer, bad store/proj/hidden.
	rc = cuda.exlr8_native_unit_dequant_f16(voidptr(unsafe { nil }), 0, 0, 128, d_out, stream)
	assert rc == cuda.es_err_invalid_arg, 'native null input rc=${rc}'
	rc = cuda.exlr8_native_unit_dequant_f16(d_in, 0, 0, 128, voidptr(unsafe { nil }), stream)
	assert rc == cuda.es_err_invalid_arg, 'native null out rc=${rc}'
	rc = cuda.exlr8_native_unit_dequant_f16(d_in, 2, 0, 128, d_out, stream)
	assert rc == cuda.es_err_invalid_arg, 'native bad store rc=${rc}'
	rc = cuda.exlr8_native_unit_dequant_f16(d_in, 0, 3, 128, d_out, stream)
	assert rc == cuda.es_err_invalid_arg, 'native bad proj rc=${rc}'
	rc = cuda.exlr8_native_unit_dequant_f16(d_in, 0, 0, 0, d_out, stream)
	assert rc == cuda.es_err_invalid_arg, 'native hidden 0 rc=${rc}'
	rc = cuda.exlr8_native_unit_dequant_f16(d_in, 0, 0, 129, d_out, stream)
	assert rc == cuda.es_err_invalid_arg, 'native hidden 129 rc=${rc}'
}

fn eg_copy_tree(src string, dst string) ! {
	if os.is_dir(src) {
		os.mkdir_all(dst)!
		for name in os.ls(src)! {
			eg_copy_tree(os.join_path(src, name), os.join_path(dst, name))!
		}
	} else {
		os.write_file(dst, os.read_file(src)!)!
	}
}

fn eg_make_release(tag string, src_name string, manifest_name string) !string {
	base := os.join_path(eg_vectors_dir(), src_name)
	tmp := os.join_path(os.temp_dir(), 'es_exlr8_gpu_${tag}_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	for rel in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'special_tokens_map.json'] {
		src := os.join_path(base, rel)
		if os.exists(src) {
			os.write_file(os.join_path(tmp, rel), os.read_file(src)!)!
		}
	}
	man_src_dir := os.join_path(base, 'manifests')
	man_dst_dir := os.join_path(tmp, 'manifests')
	os.mkdir_all(man_dst_dir)!
	entries := os.ls(man_src_dir)!
	for e in entries {
		if e == 'exlr8-manifest-${manifest_name}.json' {
			os.write_file(os.join_path(man_dst_dir, e), os.read_file(os.join_path(man_src_dir, e))!)!
		}
	}
	for sub in ['dense', 'experts', 'tokenizer'] {
		src := os.join_path(base, sub)
		if os.exists(src) {
			os.mkdir_all(os.join_path(tmp, sub))!
			for e in os.ls(src)! {
				os.write_file(os.join_path(tmp, sub, e), os.read_file(os.join_path(src, e))!)!
			}
		}
	}
	hashes_src := os.join_path(base, 'hashes')
	if os.exists(hashes_src) {
		eg_copy_tree(hashes_src, os.join_path(tmp, 'hashes'))!
	}
	cfg := '{"architectures":["Qwen4ExpForCausalLM"],"model_type":"qwen4_exp","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"rotary_dim":64,"hidden_size":128,"intermediate_size":128,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"num_experts":2,"num_experts_per_tok":1,"full_attention_interval":1,"linear_num_key_heads":0,"linear_num_value_heads":0,"vocab_size":128,"eos_token_id":127,"max_position_embeddings":128,"original_max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,"hc_count":0,"hc_lowrank":0,"ple_layer_ids":[],"mtp_num_hidden_layers":0,"layer_types":["full_attention"]}'
	os.write_file(os.join_path(tmp, 'config.json'), cfg)!
	os.write_file(os.join_path(tmp, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(tmp, 'tokenizer_config.json'), '{}')!
	return tmp
}

fn test_exlr8_decode_native_expert_gpu_f16_dispatch() ! {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU is required'
	stream := cuda.Stream(unsafe { nil })
	tmp := eg_make_release('native_expert', 'valid_release', 'golden')!
	defer {
		os.rmdir_all(tmp) or {}
	}
	mm := runtime.load_model_manifest(tmp)!
	mut s := exlr8.exlr8_decode_session_open(tmp, &mm)!
	mut shared_down := ''
	mut shared_down_proj := -1
	mut shared_layer := -1
	mut routed_gate := ''
	for name, ref in s.expert_map {
		if ref.e < 0 && ref.proj == 2 {
			shared_down = name
			shared_down_proj = ref.proj
			idx := s.expert_idx[ref.idx_idx]
			shared_layer = idx.layer
		}
		if ref.e == 0 && ref.proj == 0 && routed_gate == '' {
			routed_gate = name
		}
	}
	assert shared_down != '' && shared_down_proj == 2 && shared_layer >= 0
	// Independent oracle: read the shared down fp8b32 raw unit tensor bytes and
	// decode with the test-side oracle, then compare to GPU f16 output bits.
	idx := s.expert_idx[0]
	block := idx.blocks['shared.fp8b32'] or { panic('missing shared.fp8b32 block') }
	off, ulen := exlr8.exlr8_expert_block_entry(&block, -1, 2, 0)!
	layer_base := '${s.root}/experts/exlr8-layer-${shared_layer:03d}'
	wfile := os.read_file('${layer_base}.fp8b32.safetensors')!.bytes()
	raw := wfile[int(off)..int(off + ulen)]
	want := eg_native_expected(raw, 1, 2, idx.hidden_size)
	res := s.decode_native_expert_gpu_f16(shared_down, stream)!
	assert res.is_native, 'shared down proj should be native'
	assert res.f16.len == want.len, 'native f16 len ${res.f16.len} != ${want.len}'
	eg_check_f16_bits(res.f16, want, 'decode_native_expert_gpu_f16 ${shared_down}')

	// Parity with decode_f16_bits (same HF orientation).
	host_f16 := s.decode_f16_bits(shared_down)!
	eg_check_f16_bits(res.f16, host_f16, 'native vs decode_f16_bits')

	// Non-native routed projection must return is_native=false (no fallback decode).
	assert routed_gate != ''
	non_native := s.decode_native_expert_gpu_f16(routed_gate, stream)!
	assert !non_native.is_native, 'trellis routed projection must report is_native=false'
	assert non_native.f16.len == 0

	// Unknown tensor fails closed.
	mut failed := false
	s.decode_native_expert_gpu_f16('model.layers.0.no_such_expert', stream) or { failed = true }
	assert failed, 'unknown expert name must fail'
}

// ---- Native mxfp4/fp8b32 gate/up expert GPU oracle parity ----
// Synthetic hidden_size=256 / intermediate_size=384 (3 units) all-native
// release with mixed per-unit mxfp4/fp8b32 widths. Exercises the production
// expert projection assembly for native gate/up/down on both the default
// stream and an explicit non-blocking CUDA stream, asserting every output
// f16 bit against the independent test-side oracle assembled from the raw
// store bytes in the format's (out,in) HF orientation.

struct EgNrTensor {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn eg_nr_esc(s string) string {
	mut out := ''
	for c in s {
		if c == u8(`"`) {
			out += '\\"'
		} else if c == u8(`\\`) {
			out += '\\\\'
		} else if c == u8(`\n`) {
			out += '\\n'
		} else {
			out += c.ascii_str()
		}
	}
	return out
}

fn eg_nr_write_st(path string, meta map[string]string, tensors []EgNrTensor) ! {
	mut ts := tensors.clone()
	ts.sort(a.name < b.name)
	mut off := u64(0)
	mut ent := []string{}
	for t in ts {
		mut sh := []string{}
		for d in t.shape {
			sh << '${d}'
		}
		ent << '"${t.name}":{"dtype":"${t.dtype}","shape":[${sh.join(',')}],"data_offsets":[${off},${off + u64(t.data.len)}]}'
		off += u64(t.data.len)
	}
	mut me := []string{}
	mut keys := meta.keys()
	keys.sort()
	for k in keys {
		me << '"${k}":"${eg_nr_esc(meta[k])}"'
	}
	mut h := '{'
	if me.len > 0 {
		h += '"__metadata__":{' + me.join(',') + '},'
	}
	h += ent.join(',') + '}'
	mut out := []u8{len: 8}
	hl := u64(h.bytes().len)
	for i in 0 .. 8 {
		out[i] = u8((hl >> u64(i * 8)) & 0xff)
	}
	out << h.bytes()
	for t in ts {
		out << t.data
	}
	os.write_file(path, out.bytestr())!
}

fn eg_nr_u64le(vals []u64) []u8 {
	mut out := []u8{len: vals.len * 8}
	for i, v in vals {
		for b in 0 .. 8 {
			out[i * 8 + b] = u8((v >> u64(b * 8)) & 0xff)
		}
	}
	return out
}

fn eg_nr_i64le(vals []i64) []u8 {
	mut out := []u8{len: vals.len * 8}
	for i, v in vals {
		u := u64(v)
		for b in 0 .. 8 {
			out[i * 8 + b] = u8((u >> u64(b * 8)) & 0xff)
		}
	}
	return out
}

fn eg_nr_hash(root string, rel string) ! {
	raw := os.read_file(os.join_path(root, rel))!
	side_rel := if rel.starts_with('experts/') { 'hashes/${rel[8..]}.sha256' } else { 'hashes/${rel}.sha256' }
	side := os.join_path(root, side_rel)
	os.mkdir_all(os.dir(side))!
	os.write_file(side, '${sha256.sum(raw.bytes()).hex()} ${raw.len}\n')!
}

fn eg_nr_plan_token(e int, proj int, u int) string {
	if e < 0 {
		if proj == 0 {
			return ['fp8b32', 'mxfp4', 'fp8b32'][u]
		}
		if proj == 1 {
			return ['mxfp4', 'fp8b32', 'mxfp4'][u]
		}
		return 'mxfp4'
	}
	if e == 0 {
		if proj == 0 {
			return ['mxfp4', 'fp8b32', 'mxfp4'][u]
		}
		if proj == 1 {
			return ['fp8b32', 'mxfp4', 'fp8b32'][u]
		}
		return 'mxfp4'
	}
	if proj == 0 {
		return ['fp8b32', 'fp8b32', 'mxfp4'][u]
	}
	if proj == 1 {
		return ['mxfp4', 'fp8b32', 'mxfp4'][u]
	}
	return 'fp8b32'
}

fn eg_nr_build_fixture(tag string) !string {
	root := os.join_path(os.temp_dir(), 'es_exlr8_nr_${tag}_${os.getpid()}')
	os.rmdir_all(root) or {}
	os.mkdir_all(root)!
	src_dense := os.join_path(eg_vectors_dir(), 'valid_release', 'dense')
	os.mkdir_all(os.join_path(root, 'dense'))!
	for name in os.ls(src_dense)! {
		os.write_file(os.join_path(root, 'dense', name), os.read_file(os.join_path(src_dense, name))!)!
		eg_nr_hash(root, 'dense/${name}')!
	}
	cfg := '{"architectures":["Qwen4ExpForCausalLM"],"model_type":"qwen4_exp","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"rotary_dim":64,"hidden_size":256,"intermediate_size":384,"moe_intermediate_size":384,"shared_expert_intermediate_size":384,"num_experts":2,"num_experts_per_tok":1,"full_attention_interval":1,"linear_num_key_heads":0,"linear_num_value_heads":0,"vocab_size":128,"eos_token_id":127,"max_position_embeddings":128,"original_max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,"hc_count":0,"hc_lowrank":0,"ple_layer_ids":[],"mtp_num_hidden_layers":0,"layer_types":["full_attention"]}'
	os.write_file(os.join_path(root, 'config.json'), cfg)!
	os.write_file(os.join_path(root, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(root, 'tokenizer_config.json'), '{}')!
	os.mkdir_all(os.join_path(root, 'experts'))!
	os.mkdir_all(os.join_path(root, 'manifests'))!
	os.mkdir_all(os.join_path(root, 'hashes'))!
	hidden := 256
	units := 3
	experts := 2
	tokens := ['mxfp4', 'fp8b32']
	for si, tok in tokens {
		ub := if si == 0 { hidden * 68 } else { hidden * 128 + hidden / 8 }
		mut tensors := []EgNrTensor{}
		for proj in 0 .. 3 {
			pname := if proj == 0 { 'gate' } else if proj == 1 { 'up' } else { 'down' }
			mut rdata := []u8{len: experts * units * ub}
			for e in 0 .. experts {
				for u in 0 .. units {
					seg := eg_native_raw(si, proj, hidden, e * 41 + proj * 17 + u * 7 + si * 3 + 1)
					assert seg.len == ub
					for i in 0 .. ub {
						rdata[(e * units + u) * ub + i] = seg[i]
					}
				}
			}
			tensors << EgNrTensor{
				name:  '${tok}.${pname}'
				dtype: 'U8'
				shape: [i64(experts * units * ub)]
				data:  rdata
			}
			mut sdata := []u8{len: units * ub}
			for u in 0 .. units {
				seg := eg_native_raw(si, proj, hidden, 900 + proj * 17 + u * 7 + si * 3)
				for i in 0 .. ub {
					sdata[u * ub + i] = seg[i]
				}
			}
			tensors << EgNrTensor{
				name:  'shared.${tok}.${pname}'
				dtype: 'U8'
				shape: [i64(units * ub)]
				data:  sdata
			}
		}
		meta := {
			'format':        'exlr8-v4'
			'scheme':        'exlr8-trellis-v4'
			'layer':         '0'
			'store':         tok
			'gate_up_order': 'grouped'
			'down_order':    'item128'
			'index_file':    'exlr8-layer-000.index.safetensors'
		}
		spath := os.join_path(root, 'experts', 'exlr8-layer-000.${tok}.safetensors')
		eg_nr_write_st(spath, meta, tensors)!
		eg_nr_hash(root, 'experts/exlr8-layer-000.${tok}.safetensors')!
	}
	mut idx_tensors := []EgNrTensor{}
	for si, tok in tokens {
		ub := if si == 0 { hidden * 68 } else { hidden * 128 + hidden / 8 }
		spath := os.join_path(root, 'experts', 'exlr8-layer-000.${tok}.safetensors')
		hdr := manifest.open_safetensors_header(spath)!
		mut ridx := []i64{len: experts * 3 * units * 2}
		mut rck := []u64{len: experts * 3 * units}
		for e in 0 .. experts {
			for proj in 0 .. 3 {
				pname := if proj == 0 { 'gate' } else if proj == 1 { 'up' } else { 'down' }
				tmeta := hdr.tensors['${tok}.${pname}'] or { return error('missing store tensor') }
				tstart := int(hdr.data_offset + tmeta.offset)
				for u in 0 .. units {
					seg := eg_native_raw(si, proj, hidden, e * 41 + proj * 17 + u * 7 + si * 3 + 1)
					pos := ((e * 3 + proj) * units + u) * 2
					ridx[pos] = i64(tstart + (e * units + u) * ub)
					ridx[pos + 1] = i64(ub)
					rck[(e * 3 + proj) * units + u] = exlr8.exlr8_expert_checksum_xxh64(seg, []f32{}, []f32{},
						[]u8{})
				}
			}
		}
		idx_tensors << EgNrTensor{
			name:  '${tok}.index'
			dtype: 'I64'
			shape: [i64(experts), 3, i64(units), 2]
			data:  eg_nr_i64le(ridx)
		}
		idx_tensors << EgNrTensor{
			name:  '${tok}.checksum'
			dtype: 'U64'
			shape: [i64(experts), 3, i64(units)]
			data:  eg_nr_u64le(rck)
		}
		mut sidx := []i64{len: 3 * units * 2}
		mut sck := []u64{len: 3 * units}
		for proj in 0 .. 3 {
			pname := if proj == 0 { 'gate' } else if proj == 1 { 'up' } else { 'down' }
			tmeta := hdr.tensors['shared.${tok}.${pname}'] or { return error('missing shared store tensor') }
			tstart := int(hdr.data_offset + tmeta.offset)
			for u in 0 .. units {
				seg := eg_native_raw(si, proj, hidden, 900 + proj * 17 + u * 7 + si * 3)
				pos := (proj * units + u) * 2
				sidx[pos] = i64(tstart + u * ub)
				sidx[pos + 1] = i64(ub)
				sck[proj * units + u] = exlr8.exlr8_expert_checksum_xxh64(seg, []f32{}, []f32{}, []u8{})
			}
		}
		idx_tensors << EgNrTensor{
			name:  'shared.${tok}.index'
			dtype: 'I64'
			shape: [1, 3, i64(units), 2]
			data:  eg_nr_i64le(sidx)
		}
		idx_tensors << EgNrTensor{
			name:  'shared.${tok}.checksum'
			dtype: 'U64'
			shape: [1, 3, i64(units)]
			data:  eg_nr_u64le(sck)
		}
	}
	idx_meta := {
		'format':                'exlr8-v4'
		'scheme':                'exlr8-trellis-v4'
		'layer':                 '0'
		'widths':                ''
		'shared_widths':         ''
		'stores':                'mxfp4,fp8b32'
		'shared_stores':         'mxfp4,fp8b32'
		'trellis_files':         ''
		'store_files':           'exlr8-layer-000.mxfp4.safetensors,exlr8-layer-000.fp8b32.safetensors'
		'hidden_size':           '256'
		'moe_intermediate_size': '384'
		'n_routed_experts':      '2'
		'model':                 'SyntheticExlr8ForCausalLM'
		'num_hidden_layers':     '1'
		'first_moe_layer':       '0'
		'rotation':              'hadamard128'
		'sign_seed':             '0'
		'sharding':              'tp'
		'checksum':              'xxhash64'
		'encoder_commit':        'synthetic'
		'writer_commit':         'synthetic'
		'exllamav3_version':     '0.0.43'
	}
	eg_nr_write_st(os.join_path(root, 'experts', 'exlr8-layer-000.index.safetensors'), idx_meta,
		idx_tensors)!
	eg_nr_hash(root, 'experts/exlr8-layer-000.index.safetensors')!
	man := '{"format":"exlr8-v4-manifest","name":"nativegate","version":"1.0","set_id":"synthetic-set-1","layers":{"0":{"gate":[["mxfp4","fp8b32","mxfp4"],["fp8b32","fp8b32","mxfp4"]],"up":[["fp8b32","mxfp4","fp8b32"],["mxfp4","fp8b32","mxfp4"]],"down":["mxfp4","fp8b32"],"shared":{"gate":["fp8b32","mxfp4","fp8b32"],"up":["mxfp4","fp8b32","mxfp4"],"down":"mxfp4"}}},"dense":{"0":{"q_proj":3}},"requires":{"trellis":[],"stores":["mxfp4","fp8b32"],"mixing":"width"}}'
	os.write_file(os.join_path(root, 'manifests', 'exlr8-manifest-nativegate.json'), man)!
	eg_nr_hash(root, 'manifests/exlr8-manifest-nativegate.json')!
	return root
}

// Assemble the HF (out,in) projection from independent per-unit decodes.
fn eg_nr_projection_bits(idx &exlr8.Exlr8ExpertIndex, root string, e int, proj int) ![]u16 {
	hidden := idx.hidden_size
	inter := idx.intermediate_size
	mut expected := []u16{len: if proj == 2 { hidden * inter } else { inter * hidden }}
	mut files := map[string][]u8{}
	for u in 0 .. idx.units {
		tok := eg_nr_plan_token(e, proj, u)
		block_key := if e < 0 { 'shared.${tok}' } else { tok }
		b := idx.blocks[block_key] or { return error('missing block ${block_key}') }
		off, ulen := exlr8.exlr8_expert_block_entry(&b, e, proj, u)!
		fname := os.join_path(root, 'experts', 'exlr8-layer-000.${tok}.safetensors')
		mut fbytes := []u8{}
		if fname in files {
			fbytes = files[fname]
		} else {
			fbytes = os.read_file(fname)!.bytes()
			files[fname] = fbytes
		}
		raw := fbytes[int(off)..int(off + ulen)].clone()
		si := if tok == 'mxfp4' { 0 } else { 1 }
		unit := eg_native_expected(raw, si, proj, hidden)
		if proj == 2 {
			for h in 0 .. hidden {
				for r in 0 .. 128 {
					expected[h * inter + u * 128 + r] = unit[h * 128 + r]
				}
			}
		} else {
			for r in 0 .. 128 {
				for c in 0 .. hidden {
					expected[(u * 128 + r) * hidden + c] = unit[r * hidden + c]
				}
			}
		}
	}
	return expected
}

fn test_exlr8_decode_native_gate_up_expert_gpu_oracle_parity() ! {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU is required'
	assert exlr8.exlr8_gpu_available()
	stream := cuda.Stream(unsafe { nil })
	aux := cuda.stream_create_non_blocking()
	assert aux != stream, 'stream_create_non_blocking returned nil'
	defer {
		cuda.stream_destroy(aux)
	}
	root := eg_nr_build_fixture('gpu')!
	defer {
		os.rmdir_all(root) or {}
	}
	mm := runtime.load_model_manifest(root)!
	mut s := exlr8.exlr8_decode_session_open(root, &mm)!
	idx := s.expert_idx[0]
	assert idx.hidden_size == 256, 'fixture hidden ${idx.hidden_size}'
	assert idx.intermediate_size == 384
	assert idx.units == 3
	assert idx.hidden_size >= 256 && idx.units > 1
	// Confirm mixed per-unit widths are actually exercised.
	assert eg_nr_plan_token(0, 0, 0) != eg_nr_plan_token(0, 0, 1)
	assert eg_nr_plan_token(0, 1, 0) != eg_nr_plan_token(0, 1, 1)
	experts := [-1, 0, 1]
	prefixes := ['model.layers.0.mlp.shared_experts', 'model.layers.0.mlp.experts.0',
		'model.layers.0.mlp.experts.1']
	mut checked := 0
	for ei, e in experts {
		for proj, pname in ['gate', 'up', 'down'] {
			name := '${prefixes[ei]}.${pname}_proj.weight'
			want := eg_nr_projection_bits(&idx, root, e, proj)!
			// Host decode path (native units on the default stream).
			host := s.decode_f16_bits(name)!
			eg_check_f16_bits(host, want, 'gpu host ${name}')
			// Native GPU decode on an explicit non-blocking stream.
			res := s.decode_native_expert_gpu_f16(name, aux)!
			assert res.is_native, '${name}: expected is_native'
			assert res.f16.len == want.len, '${name}: len ${res.f16.len} != ${want.len}'
			eg_check_f16_bits(res.f16, want, 'gpu stream ${name}')
			// Raw projection f32 path on the explicit stream.
			vals := s.decode_expert_projection_stream(name, aux)!
			assert vals.len == want.len, '${name}: f32 len ${vals.len} != ${want.len}'
			mut rounded := []u16{len: vals.len}
			for i in 0 .. vals.len {
				rounded[i] = eg_f32_to_f16_bits(vals[i])
			}
			eg_check_f16_bits(rounded, want, 'gpu stream f32 ${name}')
			checked++
		}
	}
	assert checked == 9
}
