// Scope: Behavioral unit tests for raw safetensors decoding, EXL3 translation, and CLI workflows.
// Targets: read_tensor_raw, exl3_decode_scalar, dequant_exl3_matrix, translate_exl3_to_safetensors,
//          run_weight_author, run_weight_translate_exl3, and run_weight_export_patch.
// Invariants: exact F32/BF16/F16 decoding, codebook determinism, suh/svh linearity, and error rejection.
module weight_reader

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
		parts << '"${e.name}":{"dtype":"${e.dtype}","shape":[${shape_strs.join(",")}],"data_offsets":[${offset},${offset + blen}]}'
		offset += blen
	}
	hdr_bytes := '{${parts.join(",")}}'.bytes()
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
			name: 't_f32'
			dtype: 'F32'
			shape: [2, 2]
			bytes: encode_f32_le([f32(1.25), -2.5, 0.0, 3.75])
		},
		RawTensorEntry{
			name: 't_bf16'
			dtype: 'BF16'
			shape: [2, 2]
			bytes: encode_u16_le([u16(0x3f80), 0xc000, 0x3fc0, 0xbf00])
		},
		RawTensorEntry{
			name: 't_f16'
			dtype: 'F16'
			shape: [4]
			bytes: encode_u16_le([u16(0x3c00), 0xc000, 0x3800, 0x0000])
		},
		RawTensorEntry{
			name: 't_i32'
			dtype: 'I32'
			shape: [1]
			bytes: [u8(0), 0, 0, 0]
		},
		RawTensorEntry{
			name: 't_bad_f32_len'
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
		RawTensorEntry{name: 'cb0.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh)},
		RawTensorEntry{name: 'cb0.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh)},
		RawTensorEntry{name: 'cb0.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis},
		RawTensorEntry{name: 'cb0_x2.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh_x2)},
		RawTensorEntry{name: 'cb0_x2.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh)},
		RawTensorEntry{name: 'cb0_x2.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis},
		RawTensorEntry{name: 'cb0_z.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh)},
		RawTensorEntry{name: 'cb0_z.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh_zero)},
		RawTensorEntry{name: 'cb0_z.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis},
		RawTensorEntry{name: 'cb1.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh)},
		RawTensorEntry{name: 'cb1.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh)},
		RawTensorEntry{name: 'cb1.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis},
		RawTensorEntry{name: 'cb1.mcg', dtype: 'U8', shape: [4], bytes: [u8(1), 0, 0, 0]},
		RawTensorEntry{name: 'cb2.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh)},
		RawTensorEntry{name: 'cb2.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh)},
		RawTensorEntry{name: 'cb2.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis},
		RawTensorEntry{name: 'cb2.mul1', dtype: 'U8', shape: [4], bytes: [u8(1), 0, 0, 0]},
		RawTensorEntry{name: 'mt.suh', dtype: 'F32', shape: [256], bytes: encode_f32_le(suh_mt)},
		RawTensorEntry{name: 'mt.svh', dtype: 'F32', shape: [128], bytes: encode_f32_le(svh)},
		RawTensorEntry{name: 'mt.trellis', dtype: 'U8', shape: [trellis_mt.len], bytes: trellis_mt},
		RawTensorEntry{name: 'bad_dim.suh', dtype: 'F32', shape: [64], bytes: encode_f32_le([]f32{len: 64, init: f32(1.0)})},
		RawTensorEntry{name: 'bad_dim.svh', dtype: 'F32', shape: [128], bytes: encode_f32_le(svh)},
		RawTensorEntry{name: 'bad_dim.trellis', dtype: 'U8', shape: [2048], bytes: []u8{len: 2048}},
		RawTensorEntry{name: 'bad_sz.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh)},
		RawTensorEntry{name: 'bad_sz.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh)},
		RawTensorEntry{name: 'bad_sz.trellis', dtype: 'U8', shape: [17], bytes: []u8{len: 17}},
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
		RawTensorEntry{name: 'plain_1d', dtype: 'F32', shape: [3], bytes: encode_f32_le([f32(1.0), -2.0, 3.5])},
		RawTensorEntry{name: 'plain_2d', dtype: 'F32', shape: [2, 2], bytes: encode_f32_le([f32(0.5), 1.0, -1.5, 2.0])},
		RawTensorEntry{name: 'plain_3d', dtype: 'F32', shape: [2, 1, 2], bytes: encode_f32_le([f32(1.0), 2.0, 3.0, 4.0])},
		RawTensorEntry{name: 'skip_i32', dtype: 'I32', shape: [1], bytes: [u8(7), 0, 0, 0]},
		RawTensorEntry{name: 'layer.0.mlp.suh', dtype: 'F32', shape: [k_dim], bytes: encode_f32_le(suh)},
		RawTensorEntry{name: 'layer.0.mlp.svh', dtype: 'F32', shape: [n_dim], bytes: encode_f32_le(svh)},
		RawTensorEntry{name: 'layer.0.mlp.trellis', dtype: 'U8', shape: [trellis.len], bytes: trellis},
		RawTensorEntry{name: 'layer.0.mlp.mcg', dtype: 'U8', shape: [4], bytes: [u8(1), 0, 0, 0]},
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
		RawTensorEntry{name: 'bad.non128.suh', dtype: 'F32', shape: [64], bytes: encode_f32_le([]f32{len: 64, init: f32(1.0)})},
		RawTensorEntry{name: 'bad.non128.svh', dtype: 'F32', shape: [64], bytes: encode_f32_le([]f32{len: 64, init: f32(1.0)})},
		RawTensorEntry{name: 'bad.non128.trellis', dtype: 'U8', shape: [1024], bytes: []u8{len: 1024}},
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
		'lm_head.weight':                  TensorSpec{shape: [16, 16], data: mat}
		'model.layers.0.mlp.gate_proj.weight': TensorSpec{shape: [16, 16], data: mat}
		'model.layers.0.mlp.up_proj.weight':   TensorSpec{shape: [16, 16], data: mat}
		'model.layers.0.mlp.down_proj.weight': TensorSpec{shape: [16, 16], data: mat}
		'model.layers.1.mlp.gate_proj.weight': TensorSpec{shape: [16, 16], data: mat}
		'model.layers.1.mlp.up_proj.weight':   TensorSpec{shape: [16, 16], data: mat}
		'model.layers.1.mlp.down_proj.weight': TensorSpec{shape: [16, 16], data: mat}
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
		'lm_head.weight': TensorSpec{shape: [16, 16], data: mat}
	}) or { panic(err) }
	assert run_export_patch_err(model_path, no_layer_path, patch_out, 1).contains('down_proj')

	no_head_path := os.join_path(tmp_dir, 'no_head.safetensors')
	write_safetensors(no_head_path, {
		'model.layers.0.mlp.down_proj.weight': TensorSpec{shape: [16, 16], data: mat}
	}) or { panic(err) }
	assert run_export_patch_err(model_path, no_head_path, patch_out, 1).contains('no readout')
}
