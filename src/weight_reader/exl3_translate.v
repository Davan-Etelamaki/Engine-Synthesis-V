module weight_reader

import encoding.binary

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

pub fn translate_exl3_to_safetensors(in_path string, out_path string) ! {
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
	mut n_skipped := 0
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
			out_tensors[name] = TensorSpec{shape: [t.rows, t.cols], data: t.data}
			n_plain++
		} else if shape.len == 1 {
			v := store.read_tensor_1d(name)!
			out_tensors[name] = TensorSpec{shape: [v.len], data: v}
			n_plain++
		} else if shape.len >= 3 {
			sh, data := store.read_tensor_nd(name)!
			out_tensors[name] = TensorSpec{shape: sh, data: data}
			n_plain++
		}
	}
	// 2. Dequantize EXL3 stems into standard <stem>.weight [N, K]
	mut stem_list := exl3_stems.keys()
	stem_list.sort()
	for stem in stem_list {
		t := dequant_exl3_matrix(store, stem) or {
			if err.msg().contains('divisible by 128') {
				eprintln('[exl3_translate] WARNING: skipping non-128 stem ${stem}: ${err}')
				n_skipped++
				continue
			}
			return err
		}
		out_tensors['${stem}.weight'] = TensorSpec{shape: [t.rows, t.cols], data: t.data}
		n_exl3++
	}
	write_safetensors_bf16(out_path, out_tensors)!
	println('TRANSLATE_EXL3 in=${in_path} out=${out_path} exl3_translated=${n_exl3} plain_copied=${n_plain} skipped_non128=${n_skipped}')
}
