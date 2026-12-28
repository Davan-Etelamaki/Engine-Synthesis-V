// Scope: Behavioral unit tests for raw safetensors decoding, EXL3 translation, and CLI workflows.
// Targets: read_tensor_raw, exl3_decode_scalar, dequant_exl3_matrix, translate_exl3_to_safetensors,
//          run_weight_author, run_weight_translate_exl3, and run_weight_export_patch.
// Invariants: exact F32/BF16/F16 decoding, codebook determinism, suh/svh linearity, and error rejection.
module weight_reader

import crypto.sha256
import encoding.binary
import math
import os
import x.json2

struct RawTensorEntry {
	name  string
	dtype string
	shape []int
	bytes []u8
}

fn write_raw_safetensors_fixture(path string, entries []RawTensorEntry) {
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

fn encode_f32_le(vals []f32) []u8 {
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

fn encode_u16_le(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		out[i * 2 + 0] = u8(v & 0xff)
		out[i * 2 + 1] = u8((v >> 8) & 0xff)
	}
	return out
}

fn read_tensor_raw_err(path string, hdr SafeTensorsHeader, name string) string {
	read_tensor_raw(path, hdr, name) or { return err.msg() }
	return ''
}

fn dequant_exl3_err(store SafeTensorsStore, stem string) string {
	dequant_exl3_matrix(store, stem) or { return err.msg() }
	return ''
}

fn run_export_patch_err(model_path string, target_path string, out_path string, top_k int) string {
	run_weight_export_patch(model_path, target_path, out_path, top_k) or { return err.msg() }
	return ''
}

fn make_exl3_trellis_bytes(k_dim int, n_dim int, bits int) []u8 {
	total_bytes := (k_dim * n_dim * bits) / 8
	mut raw := []u8{len: total_bytes}
	for i in 0 .. total_bytes {
		raw[i] = u8((i * 73 + 19) & 0xff)
	}
	return raw
}

fn make_scale_vec(n int, base f32, step f32) []f32 {
	mut out := []f32{len: n}
	for i in 0 .. n {
		sign := if i % 2 == 0 { f32(1.0) } else { f32(-1.0) }
		out[i] = sign * (base + f32(i % 7) * step)
	}
	return out
}

fn test_read_tensor_raw_dtypes_and_errors() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_wr_raw_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	st_path := os.join_path(tmp_dir, 'mixed.safetensors')
	// F16 exact encodings: 1.0=0x3c00, -2.0=0xc000, 0.5=0x3800, 0.0=0x0000
	// BF16 exact encodings: 1.0=0x3f80, -2.0=0xc000, 1.5=0x3fc0, -0.5=0xbf00
	write_raw_safetensors_fixture(st_path, [
		RawTensorEntry{
			name:  't_f32'
			dtype: 'F32'
			shape: [2, 2]
			bytes: encode_f32_le([f32(1.25), -2.5, 0.0, 3.75])
		},
		RawTensorEntry{
			name:  't_bf16'
			dtype: 'BF16'
			shape: [2, 2]
			bytes: encode_u16_le([u16(0x3f80), 0xc000, 0x3fc0, 0xbf00])
		},
		RawTensorEntry{
			name:  't_f16'
			dtype: 'F16'
			shape: [4]
			bytes: encode_u16_le([u16(0x3c00), 0xc000, 0x3800, 0x0000])
		},
		RawTensorEntry{
			name:  't_i32'
			dtype: 'I32'
			shape: [1]
			bytes: [u8(0), 0, 0, 0]
		},
		RawTensorEntry{
			name:  't_bad_f32_len'
			dtype: 'F32'
			shape: [2]
			bytes: [u8(1), 2, 3, 4]
		},
	])

	hdr := read_safetensors_header(st_path) or { panic(err) }
	sh_f32, d_f32 := read_tensor_raw(st_path, hdr, 't_f32') or { panic(err) }
	assert sh_f32 == [2, 2]
	assert d_f32 == [f32(1.25), -2.5, 0.0, 3.75]

	sh_bf16, d_bf16 := read_tensor_raw(st_path, hdr, 't_bf16') or { panic(err) }
	assert sh_bf16 == [2, 2]
	assert d_bf16 == [f32(1.0), -2.0, 1.5, -0.5]

	sh_f16, d_f16 := read_tensor_raw(st_path, hdr, 't_f16') or { panic(err) }
	assert sh_f16 == [4]
	assert d_f16 == [f32(1.0), -2.0, 0.5, 0.0]

	assert read_tensor_raw_err(st_path, hdr, 'does_not_exist').contains('not found')
	assert read_tensor_raw_err(st_path, hdr, 't_i32').contains('unsupported dtype')
	assert read_tensor_raw_err(st_path, hdr, 't_bad_f32_len').contains('mismatch')
}

fn test_exl3_decode_scalar_codebooks() {
	samples := [u32(0), 1, 42, 0x1234, 0xabcd, 0xffff]
	for w in samples {
		// Codebook 0 formula cross-check
		mut x0 := w * u32(89226354) + u32(64248484)
		x0 = (x0 & u32(0x8fff8fff)) ^ u32(0x3b603b60)
		exp0 := f16_to_f32(u16(x0 & u32(0xffff))) + f16_to_f32(u16(x0 >> 16))
		got0 := exl3_decode_scalar(w, 0)
		assert !math.is_nan(got0) && !math.is_inf(got0, 0)
		assert got0 == exp0

		// Codebook 1 formula cross-check
		mut x1 := w * u32(0xCBAC1FED)
		x1 = (x1 & u32(0x8fff8fff)) ^ u32(0x3b603b60)
		exp1 := f16_to_f32(u16(x1 & u32(0xffff))) + f16_to_f32(u16(x1 >> 16))
		got1 := exl3_decode_scalar(w, 1)
		assert !math.is_nan(got1) && !math.is_inf(got1, 0)
		assert got1 == exp1

		// Codebook 2 formula cross-check
		x2 := w * u32(0x83DCD12D)
		b0 := int(i8(x2 & u32(0xff)))
		b1 := int(i8((x2 >> 8) & u32(0xff)))
		b2 := int(i8((x2 >> 16) & u32(0xff)))
		b3 := int(i8((x2 >> 24) & u32(0xff)))
		s2 := u16(int(0x6400) + b0 + b1 + b2 + b3)
		exp2 := f16_to_f32(s2) * f16_to_f32(u16(0x1eee)) + f16_to_f32(u16(0xc931))
		got2 := exl3_decode_scalar(w, 2)
		assert !math.is_nan(got2) && !math.is_inf(got2, 0)
		assert got2 == exp2
	}
	assert exl3_decode_scalar(0x1234, 0) == exl3_decode_scalar(0x1234, 0)
	assert exl3_decode_scalar(0x1234, 0) != exl3_decode_scalar(0x1234, 1)
	assert exl3_decode_scalar(0x1234, 1) != exl3_decode_scalar(0x1234, 2)
}

fn test_dequant_exl3_matrix_codebooks_scaling_and_errors() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_wr_exl3_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	k_dim := 128
	n_dim := 128
	bits := 2
	trellis := make_exl3_trellis_bytes(k_dim, n_dim, bits)
	suh := make_scale_vec(k_dim, 0.5, 0.1)
	mut suh_x2 := []f32{len: k_dim}
	for i, v in suh {
		suh_x2[i] = v * 2.0
	}
	svh := make_scale_vec(n_dim, 0.75, 0.05)
	svh_zero := []f32{len: n_dim}
	trellis_mt := make_exl3_trellis_bytes(256, 128, bits)
	suh_mt := make_scale_vec(256, 0.4, 0.05)

	st_path := os.join_path(tmp_dir, 'exl3_cases.safetensors')
	write_raw_safetensors_fixture(st_path, [
		RawTensorEntry{ name: 'cb0.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh) },
		RawTensorEntry{ name: 'cb0.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'cb0.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis },
		RawTensorEntry{ name: 'cb0_x2.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh_x2) },
		RawTensorEntry{ name: 'cb0_x2.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'cb0_x2.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis },
		RawTensorEntry{ name: 'cb0_z.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh) },
		RawTensorEntry{ name: 'cb0_z.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh_zero) },
		RawTensorEntry{ name: 'cb0_z.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis },
		RawTensorEntry{ name: 'cb1.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh) },
		RawTensorEntry{ name: 'cb1.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'cb1.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis },
		RawTensorEntry{ name: 'cb1.mcg', dtype: 'U8', shape: [4], bytes: [u8(1), 0, 0, 0] },
		RawTensorEntry{ name: 'cb2.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh) },
		RawTensorEntry{ name: 'cb2.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'cb2.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis },
		RawTensorEntry{ name: 'cb2.mul1', dtype: 'U8', shape: [4], bytes: [u8(1), 0, 0, 0] },
		RawTensorEntry{ name: 'mt.suh', dtype: 'F32', shape: [256], bytes: encode_f32_le(suh_mt) },
		RawTensorEntry{ name: 'mt.svh', dtype: 'F32', shape: [128], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'mt.trellis', dtype: 'U8', shape: [trellis_mt.len], bytes: trellis_mt },
		RawTensorEntry{ name: 'bad_dim.suh', dtype: 'F32', shape: [64], bytes: encode_f32_le([]f32{len: 64, init: f32(1.0)}) },
		RawTensorEntry{ name: 'bad_dim.svh', dtype: 'F32', shape: [128], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'bad_dim.trellis', dtype: 'U8', shape: [2048], bytes: []u8{len: 2048} },
		RawTensorEntry{ name: 'bad_sz.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh) },
		RawTensorEntry{ name: 'bad_sz.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'bad_sz.trellis', dtype: 'U8', shape: [17], bytes: []u8{len: 17} },
	])

	store := open_safetensors_store(st_path) or { panic(err) }
	m0 := dequant_exl3_matrix(store, 'cb0') or { panic(err) }
	m0_x2 := dequant_exl3_matrix(store, 'cb0_x2') or { panic(err) }
	m0_z := dequant_exl3_matrix(store, 'cb0_z') or { panic(err) }
	m1 := dequant_exl3_matrix(store, 'cb1') or { panic(err) }
	m2 := dequant_exl3_matrix(store, 'cb2') or { panic(err) }
	mt := dequant_exl3_matrix(store, 'mt') or { panic(err) }

	assert m0.rows == n_dim && m0.cols == k_dim && m0.data.len == n_dim * k_dim
	assert mt.rows == 128 && mt.cols == 256 && mt.data.len == 128 * 256

	mut energy0 := f64(0.0)
	for i in 0 .. m0.data.len {
		v0 := m0.data[i]
		assert !math.is_nan(v0) && !math.is_inf(v0, 0)
		assert !math.is_nan(m1.data[i]) && !math.is_inf(m1.data[i], 0)
		assert !math.is_nan(m2.data[i]) && !math.is_inf(m2.data[i], 0)
		assert math.abs(m0_x2.data[i] - v0 * 2.0) <= f32(1e-5) * (f32(1.0) + math.abs(v0))
		assert m0_z.data[i] == 0.0
		energy0 += f64(v0) * f64(v0)
	}
	assert energy0 > 0.0
	assert l2_diff_rms(m0, m1) > f32(0.0)
	assert l2_diff_rms(m1, m2) > f32(0.0)

	for v in mt.data {
		assert !math.is_nan(v) && !math.is_inf(v, 0)
	}
	assert dequant_exl3_err(store, 'bad_dim').contains('not divisible by 128')
	assert dequant_exl3_err(store, 'bad_sz').contains('not divisible by')
}

fn test_translate_exl3_to_safetensors_and_cli_wrapper() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_wr_xlat_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	k_dim := 128
	n_dim := 128
	trellis := make_exl3_trellis_bytes(k_dim, n_dim, 2)
	suh := make_scale_vec(k_dim, 0.5, 0.1)
	svh := make_scale_vec(n_dim, 0.75, 0.05)

	in_path := os.join_path(tmp_dir, 'in_exl3.safetensors')
	out1 := os.join_path(tmp_dir, 'out_direct.safetensors')
	out2 := os.join_path(tmp_dir, 'out_cli.safetensors')
	write_raw_safetensors_fixture(in_path, [
		RawTensorEntry{
			name:  'plain_1d'
			dtype: 'F32'
			shape: [3]
			bytes: encode_f32_le([f32(1.0), -2.0, 3.5])
		},
		RawTensorEntry{
			name:  'plain_2d'
			dtype: 'F32'
			shape: [2, 2]
			bytes: encode_f32_le([f32(0.5), 1.0, -1.5, 2.0])
		},
		RawTensorEntry{
			name:  'plain_3d'
			dtype: 'F32'
			shape: [2, 1, 2]
			bytes: encode_f32_le([f32(1.0), 2.0, 3.0, 4.0])
		},
		RawTensorEntry{ name: 'skip_i32', dtype: 'I32', shape: [1], bytes: [u8(7), 0, 0, 0] },
		RawTensorEntry{ name: 'layer.0.mlp.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh) },
		RawTensorEntry{ name: 'layer.0.mlp.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'layer.0.mlp.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis },
		RawTensorEntry{
			name:  'layer.0.mlp.mcg'
			dtype: 'U8'
			shape: [4]
			bytes: [u8(1), 0, 0, 0]
		},
	])

	in_store := open_safetensors_store(in_path) or { panic(err) }
	expected_w := dequant_exl3_matrix(in_store, 'layer.0.mlp') or { panic(err) }

	translate_exl3_to_safetensors(in_path, out1) or { panic(err) }
	run_weight_translate_exl3(in_path, out2) or { panic(err) }

	out_store := open_safetensors_store(out1) or { panic(err) }
	assert out_store.has_tensor('plain_1d')
	assert out_store.has_tensor('plain_2d')
	assert out_store.has_tensor('plain_3d')
	assert out_store.has_tensor('layer.0.mlp.weight')
	assert !out_store.has_tensor('skip_i32')
	assert !out_store.has_tensor('layer.0.mlp.trellis')
	assert !out_store.has_tensor('layer.0.mlp.suh')
	assert !out_store.has_tensor('layer.0.mlp.svh')
	assert !out_store.has_tensor('layer.0.mlp.mcg')

	// Non-128-aligned EXL3 stem must fail closed instead of silently skipping.
	bad_path := os.join_path(tmp_dir, 'bad_non128.safetensors')
	bad_out := os.join_path(tmp_dir, 'bad_out.safetensors')
	write_raw_safetensors_fixture(bad_path, [
		RawTensorEntry{ name: 'bad.non128.suh', dtype: 'F32', shape: [64], bytes: encode_f32_le([]f32{len: 64, init: f32(1.0)}) },
		RawTensorEntry{ name: 'bad.non128.svh', dtype: 'F32', shape: [64], bytes: encode_f32_le([]f32{len: 64, init: f32(1.0)}) },
		RawTensorEntry{ name: 'bad.non128.trellis', dtype: 'U8', shape: [1024], bytes: []u8{len: 1024} },
	])
	mut non128_err := ''
	translate_exl3_to_safetensors(bad_path, bad_out) or { non128_err = err.msg() }
	assert non128_err.contains('divisible by 128'), 'expected fail-closed non-128 error, got: ${non128_err}'

	p1 := out_store.read_tensor_1d('plain_1d') or { panic(err) }
	assert p1 == [f32(1.0), -2.0, 3.5]
	p3_sh, p3_d := out_store.read_tensor_nd('plain_3d') or { panic(err) }
	assert p3_sh == [2, 1, 2]
	assert p3_d == [f32(1.0), 2.0, 3.0, 4.0]

	got_w := out_store.read_tensor_2d('layer.0.mlp.weight') or { panic(err) }
	assert got_w.rows == expected_w.rows && got_w.cols == expected_w.cols
	for i in 0 .. got_w.data.len {
		tol := f32(1e-2) * (f32(1.0) + math.abs(expected_w.data[i]))
		assert math.abs(got_w.data[i] - expected_w.data[i]) <= tol
	}

	cli_store := open_safetensors_store(out2) or { panic(err) }
	assert cli_store.tensor_names() == out_store.tensor_names()
}

fn test_run_weight_author_and_export_patch() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_wr_cli_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	model_path := os.join_path(tmp_dir, 'wr_v1.safetensors')
	run_weight_author(model_path) or { panic(err) }
	assert os.exists(model_path)
	m := load_weight_reader_model(model_path) or { panic(err) }
	assert m.enc1_w.rows == 6 && m.enc1_w.cols == 1

	mut mat := []f32{len: 16 * 16}
	for i in 0 .. mat.len {
		mat[i] = f32(((i * 37) % 19) - 9) * f32(0.01)
	}
	target_path := os.join_path(tmp_dir, 'tiny_model.safetensors')
	write_safetensors(target_path, {
		'lm_head.weight':                      TensorSpec{ shape: [16, 16], data: mat }
		'model.layers.0.mlp.gate_proj.weight': TensorSpec{ shape: [16, 16], data: mat }
		'model.layers.0.mlp.up_proj.weight':   TensorSpec{ shape: [16, 16], data: mat }
		'model.layers.0.mlp.down_proj.weight': TensorSpec{ shape: [16, 16], data: mat }
		'model.layers.1.mlp.gate_proj.weight': TensorSpec{ shape: [16, 16], data: mat }
		'model.layers.1.mlp.up_proj.weight':   TensorSpec{ shape: [16, 16], data: mat }
		'model.layers.1.mlp.down_proj.weight': TensorSpec{ shape: [16, 16], data: mat }
	}) or { panic(err) }

	patch_out := os.join_path(tmp_dir, 'patch.json')
	run_weight_export_patch(model_path, target_path, patch_out, 2) or { panic(err) }
	patch_txt := os.read_file(patch_out) or { panic(err) }
	parsed := json2.decode[json2.Any](patch_txt) or { panic(err) }
	pm := parsed.as_map()
	assert (pm['layers'] or { json2.Any(0) }).int() == 2
	_ := (pm['edits'] or { panic('missing edits') }).as_array()

	no_layer_path := os.join_path(tmp_dir, 'no_layers.safetensors')
	write_safetensors(no_layer_path, {
		'lm_head.weight': TensorSpec{ shape: [16, 16], data: mat }
	}) or { panic(err) }
	assert run_export_patch_err(model_path, no_layer_path, patch_out, 1).contains('down_proj')

	no_head_path := os.join_path(tmp_dir, 'no_head.safetensors')
	write_safetensors(no_head_path, {
		'model.layers.0.mlp.down_proj.weight': TensorSpec{ shape: [16, 16], data: mat }
	}) or { panic(err) }
	assert run_export_patch_err(model_path, no_head_path, patch_out, 1).contains('no readout')
}

fn exlr8_f32_eq(a f32, b f32) bool {
	return math.f32_bits(a) == math.f32_bits(b)
}

fn exlr8_tile_bytes_for(bits_code int, cb int) []u8 {
	kind := if cb == 10 {
		2
	} else if cb == 8 || cb == 9 || cb == 13 || cb == 14 {
		1
	} else {
		0
	}
	unit_bits := if cb == 10 {
		if bits_code >= 200 {
			bits_code - 200
		} else if bits_code == 1 {
			4
		} else {
			bits_code
		}
	} else if kind == 1 {
		if bits_code >= 101 { bits_code - 100 } else { bits_code * 2 }
	} else {
		bits_code
	}
	states := if kind == 0 {
		256
	} else if kind == 1 {
		128
	} else {
		64
	}
	nbytes := states * unit_bits / 8
	mut raw := []u8{len: nbytes}
	for j in 0 .. nbytes {
		raw[j] = u8((37 * j + 11) % 256)
	}
	return raw
}

fn test_exlr8_codebook_ids_and_widths() {
	names := ['mcg', 'mul1', 'pmcgx', 'pmul1x', 'q7x', 'mcg-f16', 'mul1-f16', 'pmcgx-f16', 'pmul1x-f16']
	ids := [6, 7, 8, 9, 10, 11, 12, 13, 14]
	for i in 0 .. names.len {
		id := exlr8_codebook_id(names[i]) or { panic(err) }
		assert id == ids[i]
		assert exlr8_width_valid(id, if id == 10 {
			204
		} else if id == 8 || id == 9 || id == 13 || id == 14 {
			104
		} else {
			2
		})
	}
	mut bad := ''
	exlr8_codebook_id('nope') or { bad = err.msg() }
	assert bad.contains('unknown codebook')
	assert !exlr8_width_valid(6, 6) // mcg E4M3 stops at K5
	assert exlr8_width_valid(11, 6) // mcg-f16 allows K6
	assert exlr8_width_valid(8, 101) && exlr8_width_valid(8, 110)
	assert !exlr8_width_valid(8, 111) // pmcgx E4M3 stops at K5
	assert exlr8_width_valid(13, 112) // pmcgx-f16 allows K6
	assert exlr8_width_valid(9, 102) && !exlr8_width_valid(9, 112)
	assert exlr8_width_valid(10, 203) && exlr8_width_valid(10, 204) && exlr8_width_valid(10, 205)
	assert !exlr8_width_valid(10, 201) && !exlr8_width_valid(10, 206)
	assert !exlr8_width_valid(5, 2) && !exlr8_width_valid(15, 2)
	assert exlr8_width_valid(10, 1) // canonical K=1 for mixed widths
}

fn test_exlr8_codebook_vectors() {
	// FORMAT.md "Test values" state tables (expected bits are fp16 patterns).
	mcg_states := [u32(0x0000), 0x0001, 0x1234, 0x7fff, 0x8000, 0xbeef, 0xffff]
	mcg_f16 := [u16(0x3f60), 0x304e, 0x3e0f, 0x4172, 0xb915, 0xc293, 0x3acd]
	mcg_e4 := [u16(0x3f80), 0x3080, 0x3e00, 0x4180, 0xb900, 0xc280, 0x3b00]
	for i in 0 .. mcg_states.len {
		assert exlr8_f32_eq(exlr8_decode_scalar(mcg_states[i], 11), f16_to_f32(mcg_f16[i]))
		assert exlr8_f32_eq(exlr8_decode_scalar(mcg_states[i], 6), f16_to_f32(mcg_e4[i]))
	}
	mul1_f16 := [u16(0xc2e8), 0x3921, 0xb89e, 0x3fca, 0xbaf2, 0x3124, 0xb936]
	mul1_e4 := [u16(0xc300), 0x3900, 0xb880, 0x4000, 0xbb00, 0x3100, 0xb900]
	mul1_int := [i32(-510), 95, -85, 288, -128, 24, -96]
	for i in 0 .. mcg_states.len {
		assert exlr8_f32_eq(exlr8_decode_scalar(mcg_states[i], 7), f16_to_f32(mul1_e4[i]))
		got := exlr8_decode_scalar(mcg_states[i], 12)
		exp := f32(mul1_int[i]) * f32(0.00676727294921875)
		assert exlr8_f32_eq(got, exp)
	}
	pmcgx_states := [u32(0x00000), 0x00001, 0x12345, 0x7ffff, 0x80000, 0xbeef5, 0xfffff]
	pmcgx_a := [u16(0x3f60), 0xb268, 0x3e6d, 0xc120, 0x3ea4, 0xbd2e, 0xb9b0]
	pmcgx_b := [u16(0x3f60), 0x34cb, 0xc0b4, 0x1e00, 0x395c, 0x4070, 0xac60]
	pmcgx_ea := [u16(0x3f80), 0xb280, 0x3e80, 0xc100, 0x3e80, 0xbd00, 0xb980]
	pmcgx_eb := [u16(0x3f80), 0x3500, 0xc080, 0x1e00, 0x3980, 0x4080, 0xac80]
	for i in 0 .. pmcgx_states.len {
		v16 := exlr8_decode_pair(pmcgx_states[i], 13)
		assert exlr8_f32_eq(v16[0], f16_to_f32(pmcgx_a[i]))
		assert exlr8_f32_eq(v16[1], f16_to_f32(pmcgx_b[i]))
		ve := exlr8_decode_pair(pmcgx_states[i], 8)
		assert exlr8_f32_eq(ve[0], f16_to_f32(pmcgx_ea[i]))
		assert exlr8_f32_eq(ve[1], f16_to_f32(pmcgx_eb[i]))
	}
	pmul_a := [u16(0x3e8b), 0x385f, 0x3af8, 0xbb98, 0xae2e, 0xad50]
	pmul_b := [u16(0xb9a5), 0x2c37, 0x3990, 0xbef0, 0x9770, 0x3974]
	pmul_ea := [u16(0x3e80), 0x3880, 0x3b00, 0xbb80, 0xae00, 0xad80]
	pmul_eb := [u16(0xb980), 0x2c00, 0x3980, 0xbf00, 0x9800, 0x3980]
	pmul_int_a := [i32(242), 81, 129, -140, -14, -12]
	pmul_int_b := [i32(-104), 10, 103, -256, 0, 101]
	for i in 0 .. 6 {
		st := pmcgx_states[i + 1]
		v16 := exlr8_decode_pair(st, 14)
		assert exlr8_f32_eq(v16[0], f32(pmul_int_a[i]) * f32(0.00676727294921875))
		assert exlr8_f32_eq(v16[1], f32(pmul_int_b[i]) * f32(0.00676727294921875))
		ve := exlr8_decode_pair(st, 9)
		assert exlr8_f32_eq(ve[0], f16_to_f32(pmul_ea[i]))
		assert exlr8_f32_eq(ve[1], f16_to_f32(pmul_eb[i]))
		_ = pmul_a
		_ = pmul_b
	}
	q7x_states := [u32(0x00000), 0x00001, 0x12345, 0x7ffff, 0x80000, 0xbeef5, 0xfffff]
	q7x_exp := [[-3, -3, -3, -3], [2, -2, 0, 1], [0, 1, 2, -1], [0, 1, 1, 0], [-2, 2, 0, 0],
		[2, -1, 0, 1], [-1, 1, 0, 0]]
	for i in 0 .. q7x_states.len {
		v := exlr8_decode_quad(q7x_states[i])
		for j in 0 .. 4 {
			assert v[j] == f32(q7x_exp[i][j])
		}
	}
}

struct Exlr8TileVec {
	cb   int
	bits int
	sha  string
}

fn test_exlr8_tile_vectors() {
	// FORMAT.md "Test values" tiles: sha256 of the 256 fp32 values (row-major after
	// placement) for tile bytes j = (37j + 11) mod 256.
	entries := [
		Exlr8TileVec{
			cb:   6
			bits: 1
			sha:  '0f55b1ebabddf3dc'
		},
		Exlr8TileVec{
			cb:   6
			bits: 2
			sha:  '8dde4d941e508fa7'
		},
		Exlr8TileVec{
			cb:   6
			bits: 3
			sha:  '640c2065964c409d'
		},
		Exlr8TileVec{
			cb:   6
			bits: 4
			sha:  '43b9bff37b64f579'
		},
		Exlr8TileVec{
			cb:   6
			bits: 5
			sha:  'cc48fcc66caf3a41'
		},
		Exlr8TileVec{
			cb:   7
			bits: 1
			sha:  '24848da1282fbd70'
		},
		Exlr8TileVec{
			cb:   7
			bits: 2
			sha:  '5828c7200d079dad'
		},
		Exlr8TileVec{
			cb:   7
			bits: 3
			sha:  'eaa28e21af3b58e2'
		},
		Exlr8TileVec{
			cb:   7
			bits: 4
			sha:  'e24c0798dc46e799'
		},
		Exlr8TileVec{
			cb:   7
			bits: 5
			sha:  '3d1043cb44bdf76d'
		},
		Exlr8TileVec{
			cb:   8
			bits: 101
			sha:  'dd6bc537b173f3e8'
		},
		Exlr8TileVec{
			cb:   8
			bits: 102
			sha:  'f0c40ae8fe7f23d1'
		},
		Exlr8TileVec{
			cb:   8
			bits: 103
			sha:  '36a1897a31ccd5d4'
		},
		Exlr8TileVec{
			cb:   8
			bits: 104
			sha:  'd5b6cc4ed594469f'
		},
		Exlr8TileVec{
			cb:   8
			bits: 105
			sha:  '1428ff10cbc4044b'
		},
		Exlr8TileVec{
			cb:   8
			bits: 106
			sha:  'd4005af0b8591dc1'
		},
		Exlr8TileVec{
			cb:   8
			bits: 107
			sha:  'b9898c3e54ae2d7e'
		},
		Exlr8TileVec{
			cb:   8
			bits: 108
			sha:  'e407108ab19f224c'
		},
		Exlr8TileVec{
			cb:   8
			bits: 109
			sha:  '143277248d13e27c'
		},
		Exlr8TileVec{
			cb:   8
			bits: 110
			sha:  'c037dde67a1f5de4'
		},
		Exlr8TileVec{
			cb:   11
			bits: 6
			sha:  '626bfe33614027e1'
		},
		Exlr8TileVec{
			cb:   12
			bits: 6
			sha:  '8194763e86479b2e'
		},
		Exlr8TileVec{
			cb:   13
			bits: 111
			sha:  '8d06db3bf149c785'
		},
		Exlr8TileVec{
			cb:   13
			bits: 112
			sha:  'b888e32d22699015'
		},
		Exlr8TileVec{
			cb:   9
			bits: 101
			sha:  '2d5246bb48deff89'
		},
		Exlr8TileVec{
			cb:   9
			bits: 102
			sha:  '8025036245972646'
		},
		Exlr8TileVec{
			cb:   9
			bits: 103
			sha:  '37f9be48867ea152'
		},
		Exlr8TileVec{
			cb:   9
			bits: 104
			sha:  '98da956a07adbc79'
		},
		Exlr8TileVec{
			cb:   9
			bits: 105
			sha:  'f4946c25b34b2fe0'
		},
		Exlr8TileVec{
			cb:   9
			bits: 106
			sha:  '7a72d1dd5f2c8478'
		},
		Exlr8TileVec{
			cb:   9
			bits: 107
			sha:  '90a0efed5e77528e'
		},
		Exlr8TileVec{
			cb:   9
			bits: 108
			sha:  '79d9ba536e499ff0'
		},
		Exlr8TileVec{
			cb:   9
			bits: 109
			sha:  '62c17e5462268df4'
		},
		Exlr8TileVec{
			cb:   9
			bits: 110
			sha:  '8829e7991f56a46c'
		},
		Exlr8TileVec{
			cb:   14
			bits: 111
			sha:  '77a36b43b71e4c6b'
		},
		Exlr8TileVec{
			cb:   14
			bits: 112
			sha:  'aebf5b38d2a71e33'
		},
		Exlr8TileVec{
			cb:   10
			bits: 203
			sha:  '60be2fb85e3b169f'
		},
		Exlr8TileVec{
			cb:   10
			bits: 204
			sha:  '8fd430c22ac032ec'
		},
		Exlr8TileVec{
			cb:   10
			bits: 205
			sha:  '925d3df60388d162'
		},
	]
	for e in entries {
		raw := exlr8_tile_bytes_for(e.bits, e.cb)
		placed := exlr8_decode_tile_placed(raw, e.bits, e.cb) or { panic(err) }
		mut payload := []u8{cap: 1024}
		for v in placed {
			payload << u8(math.f32_bits(v) & 0xff)
			payload << u8((math.f32_bits(v) >> 8) & 0xff)
			payload << u8((math.f32_bits(v) >> 16) & 0xff)
			payload << u8((math.f32_bits(v) >> 24) & 0xff)
		}
		digest := sha256.sum(payload).hex()
		if !digest.starts_with(e.sha) {
			assert false, 'exlr8 tile hash mismatch cb=${e.cb} bits=${e.bits} got=${digest[..16]} exp=${e.sha}'
		}
	}
	mut err_txt := ''
	exlr8_decode_tile_stream([]u8{len: 16}, 1, 6) or { err_txt = err.msg() }
	assert err_txt.contains('do not match')
	mut err2 := ''
	exlr8_decode_tile_stream(exlr8_tile_bytes_for(2, 6), 2, 6) or { err2 = err.msg() }
	assert err2.len == 0
	mut err3 := ''
	exlr8_decode_tile_stream([]u8{len: 3}, 2, 6) or { err3 = err.msg() }
	assert err3.contains('multiple of 4')
}

fn test_dequant_exlr8_matrix_and_layout() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_wr_exlr8_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	k_dim := 128
	n_dim := 128
	bits_code := 2 // mcg E4M3 K2 (cb 6)
	tile_bytes := 32 * 2
	ntiles := n_dim / 16
	ktiles := k_dim / 16
	mut trellis := []u8{len: ntiles * ktiles * tile_bytes}
	for i in 0 .. trellis.len {
		trellis[i] = u8((37 * i + 11) % 256)
	}
	// Build item128-layout tile stream as the inverse permutation of the grouped file.
	mut item_trellis := []u8{len: trellis.len}
	for kt in 0 .. ktiles {
		for nt in 0 .. ntiles {
			grouped_t := kt * ntiles + nt
			u := kt / 8
			r := kt % 8
			b := nt / 8
			c := nt % 8
			item_t := u * (8 * ntiles) + b * 64 + r * 8 + c
			for j in 0 .. tile_bytes {
				item_trellis[item_t * tile_bytes + j] = trellis[grouped_t * tile_bytes + j]
			}
		}
	}
	suh := make_scale_vec(k_dim, 0.5, 0.1)
	mut suh_x2 := []f32{len: k_dim}
	for i, v in suh {
		suh_x2[i] = v * 2.0
	}
	svh := make_scale_vec(n_dim, 0.75, 0.05)
	svh_zero := []f32{len: n_dim}
	st_path := os.join_path(tmp_dir, 'exlr8_cases.safetensors')
	write_raw_safetensors_fixture(st_path, [
		RawTensorEntry{ name: 'm.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh) },
		RawTensorEntry{ name: 'm.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'm.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis },
		RawTensorEntry{ name: 'm_x2.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh_x2) },
		RawTensorEntry{ name: 'm_x2.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'm_x2.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis },
		RawTensorEntry{ name: 'm_z.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh) },
		RawTensorEntry{ name: 'm_z.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh_zero) },
		RawTensorEntry{ name: 'm_z.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis },
		RawTensorEntry{ name: 'm_item.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh) },
		RawTensorEntry{ name: 'm_item.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'm_item.trellis', dtype: 'U8', shape: [item_trellis.len], bytes: item_trellis },
		RawTensorEntry{ name: 'bad.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh) },
		RawTensorEntry{ name: 'bad.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh) },
		RawTensorEntry{ name: 'bad.trellis', dtype: 'U8', shape: [trellis.len - 1], bytes: trellis[..trellis.len - 1].clone() },
	])
	store := open_safetensors_store(st_path) or { panic(err) }
	m0 := dequant_exlr8_matrix(store, 'm', bits_code, 6, 0) or { panic(err) }
	m0_x2 := dequant_exlr8_matrix(store, 'm_x2', bits_code, 6, 0) or { panic(err) }
	m0_z := dequant_exlr8_matrix(store, 'm_z', bits_code, 6, 0) or { panic(err) }
	m_item := dequant_exlr8_matrix(store, 'm_item', bits_code, 6, 1) or { panic(err) }
	assert m0.rows == n_dim && m0.cols == k_dim && m0.data.len == n_dim * k_dim
	mut energy := f64(0.0)
	for i in 0 .. m0.data.len {
		v0 := m0.data[i]
		assert !math.is_nan(v0) && !math.is_inf(v0, 0)
		assert math.abs(m0_x2.data[i] - v0 * 2.0) <= f32(1e-5) * (f32(1.0) + math.abs(v0))
		assert m0_z.data[i] == 0.0
		// Item128 file ordering must reconstruct the same weights.
		assert exlr8_f32_eq(m0.data[i], m_item.data[i])
		energy += f64(v0) * f64(v0)
	}
	assert energy > 0.0

	mut e1 := ''
	dequant_exlr8_matrix(store, 'm', bits_code, 6, 2) or { e1 = err.msg() }
	assert e1.contains('layout')
	mut e2 := ''
	dequant_exlr8_matrix(store, 'm', 6, 6, 0) or { e2 = err.msg() }
	assert e2.contains('invalid width')
	mut e3 := ''
	dequant_exlr8_matrix(store, 'bad', bits_code, 6, 0) or { e3 = err.msg() }
	assert e3.contains('trellis size')
}
