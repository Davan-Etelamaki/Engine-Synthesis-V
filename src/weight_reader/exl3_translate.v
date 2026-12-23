module weight_reader

import encoding.binary
import loader
import math

// Pure-V EXL3 -> Plain Safetensors Format Translator.
// Implements the exact engine-synthesis-v EXL3 dequantization specification
// (es_eg2.cu + gemv_common.cuh): trellis bit-unpack + 3-inst codebook + 128-pt FWHT + suh/svh.
// Strictly a format translation layer: zero weight-analysis logic.

const exl3_inv_sqrt128 = f32(0.08838834764831845)

pub fn exl3_decode_scalar(w u32, cb int) f32 {
	if cb == 0 {
		mut x := w * u32(89226354) + u32(64248484)
		x = (x & u32(0x8fff8fff)) ^ u32(0x3b603b60)
		return f16_to_f32(u16(x & u32(0xffff))) + f16_to_f32(u16(x >> 16))
	} else if cb == 1 {
		mut x := w * u32(0xCBAC1FED)
		x = (x & u32(0x8fff8fff)) ^ u32(0x3b603b60)
		return f16_to_f32(u16(x & u32(0xffff))) + f16_to_f32(u16(x >> 16))
	} else {
		x := w * u32(0x83DCD12D)
		b0 := int(i8(x & u32(0xff)))
		b1 := int(i8((x >> 8) & u32(0xff)))
		b2 := int(i8((x >> 16) & u32(0xff)))
		b3 := int(i8((x >> 24) & u32(0xff)))
		s := u16(int(0x6400) + b0 + b1 + b2 + b3)
		return f16_to_f32(s) * f16_to_f32(u16(0x1eee)) + f16_to_f32(u16(0xc931))
	}
}

fn exl3_fshift(b u32, a u32, shift int) u32 {
	merged := (u64(a) << 32) | u64(b)
	return u32(merged >> u32(shift))
}

fn exl3_unpack_4(tile_u32 []u32, base_word int, words int, bits int, cb int, t_offset int) [4]f32 {
	b0 := (t_offset + 257) * bits - 16
	b2 := b0 + 3 * bits + 16
	mut i0 := b0 >> 5
	mut i2 := (b2 - 1) >> 5
	if i0 >= words {
		i0 -= words
	}
	if i2 >= words {
		i2 -= words
	}
	s2 := (-b2) & 31
	a := tile_u32[base_word + i0]
	b := tile_u32[base_word + i2]
	w3 := exl3_fshift(b, a, s2) & u32(0xffff)
	w2 := exl3_fshift(b, a, s2 + bits) & u32(0xffff)
	w1 := exl3_fshift(b, a, s2 + bits * 2) & u32(0xffff)
	w0 := exl3_fshift(b, a, s2 + bits * 3) & u32(0xffff)
	return [
		exl3_decode_scalar(w0, cb),
		exl3_decode_scalar(w1, cb),
		exl3_decode_scalar(w2, cb),
		exl3_decode_scalar(w3, cb),
	]!
}

pub fn fwht_128(mut buf []f32, offset int) {
	mut step := 1
	for step < 128 {
		mut i := 0
		for i < 128 {
			for j in 0 .. step {
				a := buf[offset + i + j]
				b := buf[offset + i + j + step]
				buf[offset + i + j] = a + b
				buf[offset + i + j + step] = a - b
			}
			i += step * 2
		}
		step <<= 1
	}
	for i in 0 .. 128 {
		buf[offset + i] *= exl3_inv_sqrt128
	}
}

fn dequant_exl3_block_worker(trellis_u32 []u32, suh []f32, svh []f32, out_ptr &f32, k_dim int, n_dim int, bits int, cb int, kb0 int, kb1 int) {
	ntiles_total := n_dim >> 4
	tile_u32 := 8 * bits
	n_blocks := n_dim >> 7
	mut sh := []f32{len: 128 * 128}
	mut col := []f32{len: 128}
	for kb in kb0 .. kb1 {
		for nb in 0 .. n_blocks {
			// Step 1: Decode 8x8 = 64 EXL3 16x16 tiles into sh[128, 128]
			for kt_loc in 0 .. 8 {
				kt := kb * 8 + kt_loc
				kbase := kt_loc * 16
				for nt_loc in 0 .. 8 {
					nt := nb * 8 + nt_loc
					base_w := (kt * ntiles_total + nt) * tile_u32
					for lane in 0 .. 32 {
						dn0 := lane >> 2
						dn1 := dn0 + 8
						kl := lane & 3
						idx := lane << 3
						f0 := exl3_unpack_4(trellis_u32, base_w, tile_u32, bits, cb, idx)
						f1 := exl3_unpack_4(trellis_u32, base_w, tile_u32, bits, cb, idx + 4)
						n0 := nt_loc * 16 + dn0
						n1 := nt_loc * 16 + dn1
						sh[(kbase + 2 * kl + 0) * 128 + n0] = f0[0]
						sh[(kbase + 2 * kl + 1) * 128 + n0] = f0[1]
						sh[(kbase + 2 * kl + 8) * 128 + n0] = f0[2]
						sh[(kbase + 2 * kl + 9) * 128 + n0] = f0[3]
						sh[(kbase + 2 * kl + 0) * 128 + n1] = f1[0]
						sh[(kbase + 2 * kl + 1) * 128 + n1] = f1[1]
						sh[(kbase + 2 * kl + 8) * 128 + n1] = f1[2]
						sh[(kbase + 2 * kl + 9) * 128 + n1] = f1[3]
					}
				}
			}
			// Step 2: Orthonormal FWHT-128 along N (rows of sh)
			for k_loc in 0 .. 128 {
				fwht_128(mut sh, k_loc * 128)
			}
			// Step 3: Orthonormal FWHT-128 along K (cols of sh), scale by suh[k]*svh[n], write transposed [N, K]
			k_off := kb * 128
			for n_loc in 0 .. 128 {
				for r in 0 .. 128 {
					col[r] = sh[r * 128 + n_loc]
				}
				fwht_128(mut col, 0)
				n_idx := nb * 128 + n_loc
				sv := if n_idx < svh.len { svh[n_idx] } else { f32(1.0) }
				dst_row := n_idx * k_dim + k_off
				unsafe {
					for r in 0 .. 128 {
						su := if (k_off + r) < suh.len { suh[k_off + r] } else { f32(1.0) }
						out_ptr[dst_row + r] = col[r] * sv * su
					}
				}
			}
		}
	}
}

pub fn dequant_exl3_matrix(store SafeTensorsStore, stem string) !Tensor2D {
	suh := store.read_tensor_1d('${stem}.suh')!
	svh := store.read_tensor_1d('${stem}.svh')!
	k_dim := suh.len
	n_dim := svh.len
	if k_dim <= 0 || n_dim <= 0 || k_dim % 128 != 0 || n_dim % 128 != 0 {
		return error('exl3: stem ${stem} dims [${k_dim},${n_dim}] not divisible by 128 (must be positive)')
	}
	raw := store.read_tensor_bytes('${stem}.trellis')!
	if raw.len % 4 != 0 {
		return error('exl3: stem ${stem} trellis byte size ${raw.len} not divisible by 4')
	}
	total_bits := u64(raw.len) * 8
	elems := u64(k_dim) * u64(n_dim)
	if elems == 0 || total_bits % elems != 0 {
		return error('exl3: stem ${stem} trellis byte size ${raw.len} not divisible by ${k_dim}x${n_dim}')
	}
	bits := int(total_bits / elems)
	mut cb := 0
	if store.has_tensor('${stem}.mul1') {
		mul1_raw := store.read_tensor_bytes('${stem}.mul1')!
		if mul1_raw.len < 4 {
			return error('exl3: stem ${stem} truncated .mul1 codebook selector: ${mul1_raw.len}/4 bytes')
		}
		mul_val := binary.little_endian_u32(mul1_raw[0..4])
		cb = if mul_val == u32(0x00DCD12D) { 5 } else { 2 }
	} else if store.has_tensor('${stem}.mcg') {
		cb = 1
	}
	n_u32 := raw.len / 4
	mut trellis_u32 := []u32{len: n_u32}
	for i in 0 .. n_u32 {
		trellis_u32[i] = binary.little_endian_u32(raw[i * 4..i * 4 + 4])
	}
	mut out_data := []f32{len: n_dim * k_dim}
	k_blocks := k_dim >> 7
	n_threads := runtime_num_threads()
	if n_threads > 1 && k_blocks >= 2 {
		mut threads := []thread{cap: n_threads}
		chunk := (k_blocks + n_threads - 1) / n_threads
		for t in 0 .. n_threads {
			kb0 := t * chunk
			if kb0 >= k_blocks {
				break
			}
			mut kb1 := kb0 + chunk
			if kb1 > k_blocks {
				kb1 = k_blocks
			}
			threads << spawn dequant_exl3_block_worker(trellis_u32, suh, svh, out_data.data, k_dim, n_dim, bits, cb, kb0, kb1)
		}
		threads.wait()
	} else {
		dequant_exl3_block_worker(trellis_u32, suh, svh, out_data.data, k_dim, n_dim, bits, cb, 0, k_blocks)
	}
	return Tensor2D{
		rows: n_dim
		cols: k_dim
		data: out_data
	}
}

fn collect_exl3_translated_tensors(in_path string) !(map[string]TensorSpec, int, int) {
	store := open_safetensors_store(in_path)!
	names := store.tensor_names()
	mut exl3_stems := map[string]bool{}
	for name in names {
		if name.ends_with('.trellis') {
			stem := name.all_before_last('.trellis')
			exl3_stems[stem] = true
		}
	}
	mut out_tensors := map[string]TensorSpec{}
	mut n_exl3 := 0
	mut n_plain := 0
	// 1. Copy plain float tensors (skipping .suh/.svh/.mcg/.mul1/.trellis of EXL3 stems)
	for name in names {
		if name.ends_with('.trellis') || name.ends_with('.mcg') || name.ends_with('.mul1') {
			continue
		}
		if name.ends_with('.suh') && name.all_before_last('.suh') in exl3_stems {
			continue
		}
		if name.ends_with('.svh') && name.all_before_last('.svh') in exl3_stems {
			continue
		}
		dt := store.tensor_dtype(name) or {
			return error('exl3_translate: failed to read dtype for tensor ${name}')
		}
		if !is_float_dtype(dt) {
			continue
		}
		shape := store.tensor_shape(name) or {
			return error('exl3_translate: failed to read shape for tensor ${name}')
		}
		if shape.len == 2 {
			t := store.read_tensor_2d(name)!
			out_tensors[name] = TensorSpec{ shape: [t.rows, t.cols], data: t.data }
			n_plain++
		} else if shape.len == 1 {
			v := store.read_tensor_1d(name)!
			out_tensors[name] = TensorSpec{ shape: [v.len], data: v }
			n_plain++
		} else if shape.len >= 3 {
			sh, data := store.read_tensor_nd(name)!
			out_tensors[name] = TensorSpec{ shape: sh, data: data }
			n_plain++
		}
	}
	// 2. Dequantize EXL3 stems into standard <stem>.weight [N, K]
	mut stem_list := exl3_stems.keys()
	stem_list.sort()
	for stem in stem_list {
		t := dequant_exl3_matrix(store, stem)!
		out_tensors['${stem}.weight'] = TensorSpec{ shape: [t.rows, t.cols], data: t.data }
		n_exl3++
	}
	return out_tensors, n_exl3, n_plain
}

pub fn translate_exl3_to_safetensors(in_path string, out_path string) ! {
	out_tensors, n_exl3, n_plain := collect_exl3_translated_tensors(in_path)!
	write_safetensors_bf16(out_path, out_tensors)!
	println('TRANSLATE_EXL3 in=${in_path} out=${out_path} exl3_translated=${n_exl3} plain_copied=${n_plain}')
}

fn tensor_spec_to_q4bin_input(name string, spec TensorSpec) loader.Q4BinTensorInput {
	mut shape := []i64{cap: spec.shape.len}
	for d in spec.shape {
		shape << i64(d)
	}
	if spec.shape.len == 2 {
		mut data := []u8{len: spec.data.len * 2}
		for i, v in spec.data {
			bf := f32_bits_to_bf16_rne(math.f32_bits(v))
			data[i * 2] = u8(bf & 0xff)
			data[i * 2 + 1] = u8((bf >> 8) & 0xff)
		}
		return loader.Q4BinTensorInput{
			name:  name
			dtype: 'BF16'
			shape: shape
			data:  data
		}
	}
	mut data := []u8{len: spec.data.len * 4}
	for i, v in spec.data {
		bits := math.f32_bits(v)
		data[i * 4] = u8(bits & 0xff)
		data[i * 4 + 1] = u8((bits >> 8) & 0xff)
		data[i * 4 + 2] = u8((bits >> 16) & 0xff)
		data[i * 4 + 3] = u8((bits >> 24) & 0xff)
	}
	return loader.Q4BinTensorInput{
		name:  name
		dtype: 'F32'
		shape: shape
		data:  data
	}
}

// translate_exl3_to_q4bin converts an EXL3 safetensors model into a flat .q4bin weight image
// (4 KiB-aligned tensors + per-tensor CRC32C + manifest SHA-256) using the same
// dequantized/preserved tensors produced by translate_exl3_to_safetensors.
pub fn translate_exl3_to_q4bin(in_path string, out_path string) ! {
	out_tensors, n_exl3, n_plain := collect_exl3_translated_tensors(in_path)!
	mut names := out_tensors.keys()
	names.sort()
	mut inputs := []loader.Q4BinTensorInput{cap: names.len}
	for name in names {
		inputs << tensor_spec_to_q4bin_input(name, out_tensors[name])
	}
	manifest := loader.write_q4bin_image(out_path, inputs)!
	println('TRANSLATE_EXL3_Q4BIN in=${in_path} out=${out_path} exl3_translated=${n_exl3} plain_copied=${n_plain} tensors=${manifest.entry_order.len} fingerprint=${manifest.fingerprint_hex}')
}

// ============================================================================
// EXLR8 trellis codebook / tile / matrix decode (EXLR8 v4 specification)
// ============================================================================
// Codebook ids extend the EXL3 space (0..5 untouched):
//   6 mcg E4M3, 7 mul1 E4M3, 8 pmcgx E4M3, 9 pmul1x E4M3, 10 q7x,
//   11 mcg-f16, 12 mul1-f16, 13 pmcgx-f16, 14 pmul1x-f16.
// Width code: plain K 1..6 (16-bit codebooks, integer-K pair);
//   101..112 = 100 + 2K for pair codebooks at half-integer K;
//   203/204/205 = 200 + 4K for q7x (K 0.75/1/1.25).

const exlr8_c_mul1 = f32(0.00676727294921875) // fp16 0x1eee

pub fn exlr8_codebook_id(name string) !int {
	match name {
		'mcg' { return 6 }
		'mul1' { return 7 }
		'pmcgx' { return 8 }
		'pmul1x' { return 9 }
		'q7x' { return 10 }
		'mcg-f16' { return 11 }
		'mul1-f16' { return 12 }
		'pmcgx-f16' { return 13 }
		'pmul1x-f16' { return 14 }
		else { return error('exlr8: unknown codebook ${name}') }
	}
}

fn exlr8_round_even_shift_right(val u64, shift int) u64 {
	if shift <= 0 {
		return val << u64(-shift)
	}
	if shift >= 64 {
		return 0
	}
	mut q := val >> u64(shift)
	half := u64(1) << u64(shift - 1)
	mask := (u64(1) << u64(shift)) - 1
	rem := val & mask
	if rem > half || (rem == half && (q & 1) == 1) {
		q++
	}
	return q
}

// E4M3 round-to-nearest-even, saturating to +-448, returned as f32.
pub fn exlr8_round_e4m3(v f32) f32 {
	bits := math.f32_bits(v)
	sign := bits & u32(0x80000000)
	exp := int((bits >> 23) & u32(0xff))
	mant := bits & u32(0x7fffff)
	if exp == 255 {
		if mant != 0 {
			return v
		}
		return math.f32_from_bits(sign | u32(0x43e00000)) // saturate +-Inf to +-448
	}
	if exp == 0 {
		return math.f32_from_bits(sign)
	}
	if exp >= 121 {
		// normal: value = m24 * 2^(exp-150), grid 2^(exp-130)
		mut e := exp
		m24 := u64(u32(0x800000) | mant)
		mut n := exlr8_round_even_shift_right(m24, 20)
		if n == 16 {
			e++
			n = 8
		}
		if e > 135 || (e == 135 && n > 14) {
			return math.f32_from_bits(sign | u32(0x43e00000)) // 448
		}
		out_bits := (u32(e) << 23) | (u32(n - 8) << 20)
		return math.f32_from_bits(sign | out_bits)
	}
	// subnormal E4M3 grid 2^-9
	m24 := u64(u32(0x800000) | mant)
	n := exlr8_round_even_shift_right(m24, 141 - exp)
	if n == 0 {
		return math.f32_from_bits(sign)
	}
	if n >= 8 {
		return math.f32_from_bits(sign | u32(0x3c800000)) // min normal 2^-6
	}
	vout := f32(n) * f32(0.001953125) // n * 2^-9
	if sign != 0 {
		return -vout
	}
	return vout
}

fn exlr8_f32_to_f16_bits(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & u32(0x8000))
	exp := int((bits >> 23) & u32(0xff))
	mant := bits & u32(0x7fffff)
	if exp == 255 {
		if mant != 0 {
			return sign | u16(0x7e00)
		}
		return sign | u16(0x7c00)
	}
	if exp == 0 {
		return sign
	}
	ne := exp - 127
	if ne > 15 {
		return sign | u16(0x7c00)
	}
	m24 := u64(u32(0x800000) | mant)
	if ne >= -14 {
		mut e := ne
		mut n := exlr8_round_even_shift_right(m24, 13)
		if n == 2048 {
			e++
			n = 1024
		}
		if e > 15 {
			return sign | u16(0x7c00)
		}
		return sign | u16((e + 15) << 10) | u16(n & 0x3ff)
	}
	// fp16 subnormal grid 2^-24
	shift := 126 - exp
	if shift < 0 {
		return sign | u16(0x7c00)
	}
	n := exlr8_round_even_shift_right(m24, shift)
	if n >= 1024 {
		return sign | u16(0x0400)
	}
	return sign | u16(n)
}

fn exlr8_f16_round(v f32) f32 {
	return f16_to_f32(exlr8_f32_to_f16_bits(v))
}

fn exlr8_mcg_v(state u32, f16_only bool) f32 {
	mut x := (state & u32(0xffff)) * u32(0xCBAC1FED)
	x = (x & u32(0x8fff8fff)) ^ u32(0x3b603b60)
	v := exlr8_f16_round(f16_to_f32(u16(x & u32(0xffff))) + f16_to_f32(u16(x >> 16)))
	if f16_only {
		return v
	}
	return exlr8_round_e4m3(v)
}

fn exlr8_int2048_f16_bits(n int) u16 {
	// exact fp16 bit pattern for integers in [1024, 2047] (ulp 1)
	return u16(0x6400 + (n - 1024))
}

fn exlr8_mul1_sum(state u32) u32 {
	x := (state & u32(0xffff)) * u32(0x83DCD12D)
	return (x & 0xff) + ((x >> 8) & 0xff) + ((x >> 16) & 0xff) + ((x >> 24) & 0xff)
}

fn exlr8_mul1_v(state u32, f16_only bool) f32 {
	s := exlr8_mul1_sum(state)
	if f16_only {
		return f32(int(s) - 510) * exlr8_c_mul1
	}
	// fp16 fma of fp16(1024+s) * c + d, single rounding
	h := f64(f16_to_f32(exlr8_int2048_f16_bits(1024 + int(s))))
	v := f32(h * f64(f16_to_f32(u16(0x1eee))) + f64(f16_to_f32(u16(0xc931))))
	return exlr8_round_e4m3(exlr8_f16_round(v))
}

fn exlr8_pmul1x_sums(w u32) (u32, u32) {
	s := w & u32(0xfffff)
	x1 := s * u32(0x13755EC1)
	x2 := s * u32(0xF8D9B559)
	s0 := (x1 & 0xff) + ((x1 >> 8) & 0xff) + ((x2 >> 16) & 0xff) + ((x2 >> 24) & 0xff)
	s1 := ((x1 >> 16) & 0xff) + ((x1 >> 24) & 0xff) + (x2 & 0xff) + ((x2 >> 8) & 0xff)
	return s0, s1
}

fn exlr8_pmul1x_v(w u32, f16_only bool) (f32, f32) {
	s0, s1 := exlr8_pmul1x_sums(w)
	if f16_only {
		return f32(int(s0) - 510) * exlr8_c_mul1, f32(int(s1) - 510) * exlr8_c_mul1
	}
	k_inv := f64(f16_to_f32(u16(0x1eee)))
	k_bias := f64(f16_to_f32(u16(0xc931)))
	v0 := exlr8_round_e4m3(exlr8_f16_round(f32(f64(f16_to_f32(exlr8_int2048_f16_bits(1024 + int(s0)))) * k_inv + k_bias)))
	v1 := exlr8_round_e4m3(exlr8_f16_round(f32(f64(f16_to_f32(exlr8_int2048_f16_bits(1024 + int(s1)))) * k_inv + k_bias)))
	return v0, v1
}

pub fn exlr8_decode_scalar(w u32, cb int) f32 {
	match cb {
		6 { return exlr8_mcg_v(w, false) }
		7 { return exlr8_mul1_v(w, false) }
		11 { return exlr8_mcg_v(w, true) }
		12 { return exlr8_mul1_v(w, true) }
		else { return f32(math.nan()) }
	}
}

pub fn exlr8_decode_pair(w u32, cb int) [2]f32 {
	s := w & u32(0xfffff)
	mut out := [2]f32{}
	if cb == 8 || cb == 13 {
		f16_only := cb == 13
		x0 := (s * u32(0xCBAC1FED))
		x1 := (s * u32(0xBCA14C51))
		m0 := (x0 & u32(0x8fff8fff)) ^ u32(0x3b603b60)
		m1 := (x1 & u32(0x8fff8fff)) ^ u32(0x3b603b60)
		v0 := exlr8_f16_round(f16_to_f32(u16(m0 & u32(0xffff))) + f16_to_f32(u16(m1 >> 16)))
		v1 := exlr8_f16_round(f16_to_f32(u16(m0 >> 16)) + f16_to_f32(u16(m1 & u32(0xffff))))
		if f16_only {
			out[0] = v0
			out[1] = v1
		} else {
			out[0] = exlr8_round_e4m3(v0)
			out[1] = exlr8_round_e4m3(v1)
		}
	} else if cb == 9 || cb == 14 {
		v0, v1 := exlr8_pmul1x_v(s, cb == 14)
		out[0] = v0
		out[1] = v1
	} else {
		out[0] = f32(math.nan())
		out[1] = f32(math.nan())
	}
	return out
}

fn exlr8_popcount6(v u32) int {
	mut n := 0
	for b in 0 .. 6 {
		n += int((v >> u32(b)) & 1)
	}
	return n
}

pub fn exlr8_decode_quad(w u32) [4]f32 {
	mut out := [4]f32{}
	x := w << 12
	h1 := u32((u64(x) * u64(0x13755EC1)) >> 32)
	h2 := u32((u64(x) * u64(0xF8D9B559)) >> 32)
	out[0] = f32(exlr8_popcount6(h1 & u32(0x3f)) - 3)
	out[1] = f32(exlr8_popcount6((h1 >> 8) & u32(0x3f)) - 3)
	out[2] = f32(exlr8_popcount6(h2 & u32(0x3f)) - 3)
	out[3] = f32(exlr8_popcount6((h2 >> 8) & u32(0x3f)) - 3)
	return out
}

pub fn exlr8_width_valid(codebook_id int, bits_code int) bool {
	if codebook_id < 6 || codebook_id > 14 {
		return false
	}
	if codebook_id == 10 {
		k4 := if bits_code >= 200 {
			bits_code - 200
		} else if bits_code == 1 {
			4
		} else {
			bits_code
		}
		return k4 == 3 || k4 == 4 || k4 == 5
	}
	pair := codebook_id == 8 || codebook_id == 9 || codebook_id == 13 || codebook_id == 14
	f16 := codebook_id >= 11
	if pair {
		mut k2 := 0
		if bits_code >= 101 && bits_code <= 112 {
			k2 = bits_code - 100
		} else if bits_code >= 1 && bits_code <= 6 {
			k2 = bits_code * 2
		} else {
			return false
		}
		max_k2 := if f16 { 12 } else { 10 }
		return k2 >= 1 && k2 <= max_k2
	}
	if bits_code < 1 {
		return false
	}
	return bits_code <= if f16 { 6 } else { 5 }
}

fn exlr8_kind_unit_bits(codebook_id int, bits_code int) (int, int) {
	if codebook_id == 10 {
		k4 := if bits_code >= 200 {
			bits_code - 200
		} else if bits_code == 1 {
			4
		} else {
			bits_code
		}
		return 2, k4
	}
	if codebook_id == 8 || codebook_id == 9 || codebook_id == 13 || codebook_id == 14 {
		k2 := if bits_code >= 101 { bits_code - 100 } else { bits_code * 2 }
		return 1, k2
	}
	return 0, bits_code
}

fn exlr8_read_state(words []u32, end_bit int, width int) u32 {
	total := words.len * 32
	mut start := (end_bit - width) % total
	if start < 0 {
		start += total
	}
	wi := start >> 5
	off := start & 31
	w0 := words[wi]
	w1 := words[(wi + 1) % words.len]
	pair := (u64(w0) << 32) | u64(w1)
	return u32((pair << u32(off)) >> u32(64 - width))
}

fn exlr8_words_from_bytes(tile []u8) []u32 {
	mut words := []u32{len: tile.len / 4}
	for i in 0 .. words.len {
		words[i] = binary.little_endian_u32(tile[i * 4..i * 4 + 4])
	}
	return words
}

// Decode one 32*K-byte tile to 256 fp32 weights in spec stream order (j=8t+i).
pub fn exlr8_decode_tile_stream(tile []u8, bits_code int, codebook_id int) ![256]f32 {
	if !exlr8_width_valid(codebook_id, bits_code) {
		return error('exlr8: invalid width code ${bits_code} for codebook id ${codebook_id}')
	}
	if tile.len == 0 || tile.len % 4 != 0 {
		return error('exlr8: tile byte length ${tile.len} must be a positive multiple of 4')
	}
	kind, unit_bits := exlr8_kind_unit_bits(codebook_id, bits_code)
	states := if kind == 0 {
		256
	} else if kind == 1 {
		128
	} else {
		64
	}
	if tile.len * 8 != states * unit_bits {
		return error('exlr8: tile bytes ${tile.len} do not match ${states}x${unit_bits} bits')
	}
	words := exlr8_words_from_bytes(tile)
	mut vals := [256]f32{}
	if kind == 0 {
		for j in 0 .. 256 {
			st := exlr8_read_state(words, (j + 1) * unit_bits, 16)
			vals[j] = exlr8_decode_scalar(st, codebook_id)
		}
	} else if kind == 1 {
		for p in 0 .. 128 {
			st := exlr8_read_state(words, (p + 1) * unit_bits, 20)
			v := exlr8_decode_pair(st, codebook_id)
			vals[2 * p] = v[0]
			vals[2 * p + 1] = v[1]
		}
	} else {
		for q in 0 .. 64 {
			st := exlr8_read_state(words, (q + 1) * unit_bits, 20)
			v := exlr8_decode_quad(st)
			vals[4 * q] = v[0]
			vals[4 * q + 1] = v[1]
			vals[4 * q + 2] = v[2]
			vals[4 * q + 3] = v[3]
		}
	}
	return vals
}

// Decode and apply FORMAT.md tile placement, returning row-major (input, output).
pub fn exlr8_decode_tile_placed(tile []u8, bits_code int, codebook_id int) ![256]f32 {
	stream := exlr8_decode_tile_stream(tile, bits_code, codebook_id)!
	mut out := [256]f32{}
	for t in 0 .. 32 {
		r0 := 2 * (t % 4)
		c0 := t / 4
		rows := [r0, r0 + 1, r0 + 8, r0 + 9, r0, r0 + 1, r0 + 8, r0 + 9]
		cols := [c0, c0, c0, c0, c0 + 8, c0 + 8, c0 + 8, c0 + 8]
		for i in 0 .. 8 {
			out[rows[i] * 16 + cols[i]] = stream[t * 8 + i]
		}
	}
	return out
}

fn exlr8_tile_file_index(kt int, nt int, ntiles int, layout int) int {
	if layout == 0 {
		return kt * ntiles + nt
	}
	u := kt / 8
	r := kt % 8
	b := nt / 8
	c := nt % 8
	return u * (8 * ntiles) + b * 64 + r * 8 + c
}

// Dequantize a trellis-stored matrix (dense trellis layout) into row-major
// [n_dim, k_dim] fp32, mirroring dequant_exl3_matrix but for EXLR8 codebooks.
// layout 0 = grouped, 1 = item128.
pub fn dequant_exlr8_matrix(store SafeTensorsStore, stem string, bits_code int, codebook_id int, layout int) !Tensor2D {
	return dequant_exlr8_matrix_named(store, stem, '${stem}.trellis', bits_code, codebook_id, layout)
}

// dequant_exlr8_matrix_named dequantizes a trellis matrix whose stored trellis
// tensor is named explicitly (EXLR8 dense files suffix trellis tensors with
// the codebook name for non-default codebooks, e.g. q_proj.k3.trellis.pmcgx).
pub fn dequant_exlr8_matrix_named(store SafeTensorsStore, stem string, trellis_name string, bits_code int, codebook_id int, layout int) !Tensor2D {
	if layout != 0 && layout != 1 {
		return error('exlr8: layout must be 0 (grouped) or 1 (item128)')
	}
	if !exlr8_width_valid(codebook_id, bits_code) {
		return error('exlr8: invalid width code ${bits_code} for codebook id ${codebook_id}')
	}
	suh := store.read_tensor_1d('${stem}.suh')!
	svh := store.read_tensor_1d('${stem}.svh')!
	k_dim := suh.len
	n_dim := svh.len
	if k_dim <= 0 || n_dim <= 0 || k_dim % 128 != 0 || n_dim % 128 != 0 {
		return error('exlr8: stem ${stem} dims [${k_dim},${n_dim}] not divisible by 128')
	}
	raw := store.read_tensor_bytes(trellis_name)!
	kind, unit_bits := exlr8_kind_unit_bits(codebook_id, bits_code)
	states := if kind == 0 {
		256
	} else if kind == 1 {
		128
	} else {
		64
	}
	tile_bytes := states * unit_bits / 8
	ntiles := n_dim / 16
	ktiles := k_dim / 16
	total_elems := u64(n_dim) * u64(k_dim)
	if total_elems > u64(0x7fffffff) {
		return error('exlr8: stem ${stem} dims [${k_dim},${n_dim}] exceed INT_MAX')
	}
	expected_bytes := u64(ntiles) * u64(ktiles) * u64(tile_bytes)
	if u64(raw.len) != expected_bytes {
		return error('exlr8: stem ${stem} trellis size ${raw.len} != ${ntiles}x${ktiles}x${tile_bytes}')
	}
	mut out_data := []f32{len: int(total_elems)}
	mut sh := []f32{len: 128 * 128}
	mut col := []f32{len: 128}
	for kb in 0 .. (k_dim / 128) {
		for nb in 0 .. (n_dim / 128) {
			for kt_loc in 0 .. 8 {
				kt := kb * 8 + kt_loc
				for nt_loc in 0 .. 8 {
					nt := nb * 8 + nt_loc
					ti := exlr8_tile_file_index(kt, nt, ntiles, layout)
					tile := raw[ti * tile_bytes..ti * tile_bytes + tile_bytes]
					placed := exlr8_decode_tile_placed(tile, bits_code, codebook_id)!
					kbase := kt_loc * 16
					nbase := nt_loc * 16
					for r in 0 .. 16 {
						for c in 0 .. 16 {
							sh[(kbase + r) * 128 + nbase + c] = placed[r * 16 + c]
						}
					}
				}
			}
			for k_loc in 0 .. 128 {
				fwht_128(mut sh, k_loc * 128)
			}
			k_off := kb * 128
			for n_loc in 0 .. 128 {
				for r in 0 .. 128 {
					col[r] = sh[r * 128 + n_loc]
				}
				fwht_128(mut col, 0)
				n_idx := nb * 128 + n_loc
				sv := svh[n_idx]
				dst_row := n_idx * k_dim + k_off
				for r in 0 .. 128 {
					out_data[dst_row + r] = col[r] * sv * suh[k_off + r]
				}
			}
		}
	}
	return Tensor2D{
		rows: n_dim
		cols: k_dim
		data: out_data
	}
}
