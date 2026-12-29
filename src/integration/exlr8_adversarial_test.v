module integration

// Adversarial EXLR8 loader tests: safetensors manifest qheal overlays, bundled
// TP index slices, expert header/codebook validation through real decode
// sessions, width plan length enforcement, bounded metadata parsing, and
// release hash sidecar verification on the production open path.

import crypto.sha256
import loader.exlr8
import loader.fitq
import loader.manifest
import loader.ple
import math
import os

struct Exlr8AdvTensor {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn exlr8_adv_esc(s string) string {
	mut out := ''
	for c in s {
		if c == u8(`"`) {
			out += '\\"'
		} else if c == u8(`\\`) {
			out += '\\\\'
		} else if c == u8(`\n`) {
			out += '\\n'
		} else if c == u8(`\r`) {
			out += '\\r'
		} else if c == u8(`\t`) {
			out += '\\t'
		} else {
			out += c.ascii_str()
		}
	}
	return out
}

fn exlr8_adv_write_st(path string, meta map[string]string, tensors []Exlr8AdvTensor, pad8 bool) ! {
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
		me << '"${k}":"${exlr8_adv_esc(meta[k])}"'
	}
	mut h := '{'
	if me.len > 0 {
		h += '"__metadata__":{' + me.join(',') + '}'
		if ent.len > 0 {
			h += ','
		}
	}
	h += ent.join(',') + '}'
	mut hb := h.bytes()
	if pad8 {
		npad := (8 - hb.len % 8) % 8
		for _ in 0 .. npad {
			hb << u8(` `)
		}
	}
	mut out := []u8{len: 8}
	hl := u64(hb.len)
	for i in 0 .. 8 {
		out[i] = u8((hl >> u64(i * 8)) & 0xff)
	}
	out << hb
	for t in ts {
		out << t.data
	}
	os.write_file(path, out.bytestr())!
}

fn exlr8_adv_load_tensors(path string) !(map[string]string, []Exlr8AdvTensor) {
	hdr := manifest.open_safetensors_header(path)!
	mut meta := hdr.metadata.clone()
	mut ts := []Exlr8AdvTensor{}
	mut names := hdr.tensors.keys()
	names.sort()
	for n in names {
		tm := hdr.tensors[n]
		raw := exlr8.exlr8_read_tensor_bytes(&hdr, n)!
		ts << Exlr8AdvTensor{
			name:  n
			dtype: tm.dtype
			shape: tm.shape.clone()
			data:  raw
		}
	}
	return meta, ts
}

fn exlr8_adv_read_tensor(path string, name string) !Exlr8AdvTensor {
	hdr := manifest.open_safetensors_header(path)!
	tm := hdr.tensors[name] or { return error('missing fixture tensor ${name} in ${path}') }
	raw := exlr8.exlr8_read_tensor_bytes(&hdr, name)!
	return Exlr8AdvTensor{
		name:  name
		dtype: tm.dtype
		shape: tm.shape.clone()
		data:  raw
	}
}

fn exlr8_adv_copy_dir(src string, dst string) ! {
	os.mkdir_all(dst)!
	for entry in os.ls(src)! {
		sp := os.join_path(src, entry)
		dp := os.join_path(dst, entry)
		if os.is_dir(sp) {
			exlr8_adv_copy_dir(sp, dp)!
		} else {
			os.write_file(dp, os.read_file(sp)!)!
		}
	}
}

fn exlr8_adv_stage(tag string) !string {
	src := os.join_path(os.dir(@FILE), '..', 'loader', 'exlr8_vectors', 'valid_release')
	base := os.join_path(os.temp_dir(), 'exlr8_adv_${tag}_${os.getpid()}')
	os.rmdir_all(base) or {}
	os.mkdir_all(base)!
	exlr8_adv_copy_dir(src, base)!
	cfg := '{"model_type":"qwen4_exp","architectures":["Qwen4ExpForModel"],"hidden_size":128,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"intermediate_size":128,"vocab_size":128}'
	os.write_file(os.join_path(base, 'config.json'), cfg)!
	return base
}

fn exlr8_adv_update_hash(root string, rel string) ! {
	raw := os.read_file(os.join_path(root, rel))!
	side := exlr8.exlr8_release_hash_sidecar(rel)
	full := os.join_path(root, side)
	os.mkdir_all(os.dir(full))!
	os.write_file(full, '${sha256.sum(raw.bytes()).hex()} ${raw.len}\n')!
}

fn exlr8_adv_rewrite_file(root string, rel string, meta map[string]string, tensors []Exlr8AdvTensor, pad8 bool) ! {
	path := os.join_path(root, rel)
	exlr8_adv_write_st(path, meta, tensors, pad8)!
	exlr8_adv_update_hash(root, rel)!
}

fn exlr8_adv_fixture_manifest_text(name string) !string {
	base := os.join_path(os.dir(@FILE), '..', 'loader', 'exlr8_vectors', 'valid_release', 'manifests')
	return os.read_file(os.join_path(base, 'exlr8-manifest-${name}.json'))!
}

fn exlr8_adv_f32_bytes(vals []f32) []u8 {
	mut out := []u8{len: vals.len * 4}
	for i, v in vals {
		bits := math.f32_bits(v)
		out[i * 4] = u8(bits & 0xff)
		out[i * 4 + 1] = u8((bits >> 8) & 0xff)
		out[i * 4 + 2] = u8((bits >> 16) & 0xff)
		out[i * 4 + 3] = u8((bits >> 24) & 0xff)
	}
	return out
}

fn exlr8_adv_scale_f16_bytes(raw []u8, factor f32) []u8 {
	mut out := []u8{len: raw.len}
	for i in 0 .. raw.len / 2 {
		bits := u16(raw[i * 2]) | (u16(raw[i * 2 + 1]) << 8)
		scaled := fitq.fitq_f32_to_f16_bits(fitq.fitq_f16_to_f32(bits) * factor)
		out[i * 2] = u8(scaled & 0xff)
		out[i * 2 + 1] = u8(scaled >> 8)
	}
	return out
}

fn exlr8_adv_write_manifest_st(root string, name string, manifest_json string, extra map[string]string, tensors []Exlr8AdvTensor) !string {
	path := os.join_path(root, 'manifests', 'exlr8-manifest-${name}.safetensors')
	mut meta := {
		'format':   exlr8.exlr8_manifest_v4_format
		'manifest': manifest_json
	}
	for k, v in extra {
		meta[k] = v
	}
	exlr8_adv_write_st(path, meta, tensors, true)!
	return path
}

fn exlr8_adv_expect_safetensors_err(path string, label string) {
	mut failed := false
	exlr8.exlr8_manifest_load_safetensors(path) or {
		failed = true
		exlr8.Exlr8Manifest{}
	}
	assert failed, 'expected safetensors manifest rejection for ${label}'
}

fn test_exlr8_safetensors_manifest_qheal_validation() {
	root := exlr8_adv_stage('qheal') or { panic(err) }
	defer {
		os.rmdir_all(root) or {}
	}
	golden_json := exlr8_adv_fixture_manifest_text('golden')!
	qheal_json := golden_json.replace('"name": "golden"', '"name": "qheal"')
	dense_path := os.join_path(root, 'dense', 'exlr8-dense-000.safetensors')
	vocab_path := os.join_path(root, 'dense', 'exlr8-vocab.safetensors')
	idx_path := os.join_path(root, 'experts', 'exlr8-layer-000.index.safetensors')
	base_expert_svh := exlr8_adv_read_tensor(idx_path, 'k0p5.gate.svh')!
	base_dense_svh := exlr8_adv_read_tensor(dense_path, 'q_proj.k3.svh')!
	norm_data := exlr8_adv_f32_bytes([]f32{len: 128, init: f32(1.5)})
	attn_norm_data := exlr8_adv_f32_bytes([]f32{len: 128, init: f32(2.0)})
	overlays := [
		Exlr8AdvTensor{
			name:  'vocab.norm.weight'
			dtype: 'F32'
			shape: [i64(128)]
			data:  norm_data
		},
		Exlr8AdvTensor{
			name:  'dense.L000.attn_norm.weight'
			dtype: 'F32'
			shape: [i64(128)]
			data:  attn_norm_data
		},
		Exlr8AdvTensor{
			name:  'dense.L000.q_proj.k3.svh'
			dtype: 'F16'
			shape: [i64(128)]
			data:  exlr8_adv_scale_f16_bytes(base_dense_svh.data, f32(0.5))
		},
		Exlr8AdvTensor{
			name:  'experts.L000.k0p5.gate.svh'
			dtype: 'F16'
			shape: [i64(2), i64(128)]
			data:  exlr8_adv_scale_f16_bytes(base_expert_svh.data, f32(0.5))
		},
	]
	qh_path := exlr8_adv_write_manifest_st(root, 'qheal', qheal_json, {
		'name':   'qheal'
		'set_id': 'synthetic-set-1'
	}, overlays)!
	exlr8_adv_update_hash(root, 'manifests/exlr8-manifest-qheal.safetensors')!
	m := exlr8.exlr8_manifest_load(root, 'qheal')!
	assert m.from_safetensors
	assert m.name == 'qheal'
	assert m.qheal.len == 4
	assert m.qheal['vocab.norm.weight'].stored == 'norm.weight'
	// Positive control: qheal vectors/side vectors actually change decoded
	// tensors (base checksums still verified against the unmodified base).
	mm := exlr8.exlr8_build_model_manifest(root, 'qheal')!
	mut s_qh := exlr8.exlr8_decode_session_open_named(root, &mm, 'qheal')!
	mm_g := exlr8.exlr8_build_model_manifest(root, 'golden')!
	mut s_base := exlr8.exlr8_decode_session_open_named(root, &mm_g, 'golden')!
	norm := s_qh.decode_f32('model.norm.weight')!
	assert norm.len == 128
	for v in norm {
		assert v == f32(1.5)
	}
	anorm := s_qh.decode_f32('model.layers.0.attn_norm.weight')!
	for v in anorm {
		assert v == f32(2.0)
	}
	base_q := s_base.decode_f32('model.layers.0.q_proj')!
	qh_q := s_qh.decode_f32('model.layers.0.q_proj')!
	assert base_q.len == qh_q.len
	mut dense_changed := false
	for i in 0 .. base_q.len {
		assert math.abs(qh_q[i] - base_q[i] * f32(0.5)) <= f32(1e-5),
			'dense qheal svh[${i}] ${qh_q[i]} != ${base_q[i]} * 0.5'
		if qh_q[i] != base_q[i] {
			dense_changed = true
		}
	}
	assert dense_changed
	base_g := s_base.decode_f32('model.layers.0.mlp.experts.0.gate_proj.weight')!
	qh_g := s_qh.decode_f32('model.layers.0.mlp.experts.0.gate_proj.weight')!
	assert base_g.len == qh_g.len
	mut expert_changed := false
	for i in 0 .. base_g.len {
		assert math.abs(qh_g[i] - base_g[i] * f32(0.5)) <= f32(1e-5),
			'expert qheal svh[${i}] ${qh_g[i]} != ${base_g[i]} * 0.5'
		if qh_g[i] != base_g[i] {
			expert_changed = true
		}
	}
	assert expert_changed

	// Negative qheal overlays: forbidden discrete/record/checksum/sign/index
	// tensors, absent names, invalid namespaces, dtype/shape mismatch, non-finite
	// values, and header name/set_id mismatches.
	trellis := exlr8_adv_read_tensor(dense_path, 'q_proj.k3.trellis.pmcgx')!
	record := exlr8_adv_read_tensor(dense_path, 'q_proj.k3.record')!
	checksum := exlr8_adv_read_tensor(dense_path, 'q_proj.k3.checksum')!
	exp_index := exlr8_adv_read_tensor(idx_path, 'k0p5.index')!
	signs_in := exlr8_adv_read_tensor(idx_path, 'signs.in')!
	mut neg := [][]string{}
	neg << ['forbidden-trellis', 'dense.L000.q_proj.k3.trellis.pmcgx']
	neg << ['forbidden-record', 'dense.L000.q_proj.k3.record']
	neg << ['forbidden-checksum', 'dense.L000.q_proj.k3.checksum']
	neg << ['forbidden-expert-index', 'experts.L000.k0p5.index']
	neg << ['forbidden-expert-signs', 'experts.L000.signs.in']
	neg << ['absent-dense', 'dense.L000.no_such_tensor']
	neg << ['absent-vocab', 'vocab.no_such_tensor']
	neg << ['absent-expert', 'experts.L000.k0p5.gate.no_such']
	neg << ['bad-namespace', 'bogus.something']
	neg << ['bad-extra', 'extra.vision']
	for item in neg {
		tag := item[0]
		full := item[1]
		mut tv := Exlr8AdvTensor{
			name:  full
			dtype: 'U8'
			shape: [i64(1)]
			data:  [u8(0)]
		}
		if full.contains('.trellis') {
			tv = Exlr8AdvTensor{
				name:  full
				dtype: trellis.dtype
				shape: trellis.shape.clone()
				data:  []u8{len: trellis.data.len}
			}
		} else if full.ends_with('record') {
			tv = Exlr8AdvTensor{
				name:  full
				dtype: record.dtype
				shape: record.shape.clone()
				data:  []u8{len: record.data.len}
			}
		} else if full.ends_with('checksum') {
			tv = Exlr8AdvTensor{
				name:  full
				dtype: checksum.dtype
				shape: checksum.shape.clone()
				data:  []u8{len: checksum.data.len}
			}
		} else if full.ends_with('index') {
			tv = Exlr8AdvTensor{
				name:  full
				dtype: exp_index.dtype
				shape: exp_index.shape.clone()
				data:  []u8{len: exp_index.data.len}
			}
		} else if full.ends_with('signs.in') {
			tv = Exlr8AdvTensor{
				name:  full
				dtype: signs_in.dtype
				shape: signs_in.shape.clone()
				data:  []u8{len: signs_in.data.len}
			}
		}
		mut mj := golden_json.replace('"name": "golden"', '"name": "${tag}"')
		p := exlr8_adv_write_manifest_st(root, 'bad-${tag}', mj, {}, [tv])!
		exlr8_adv_expect_safetensors_err(p, tag)
	}

	// dtype / shape / finite violations.
	bad_dtype_path := exlr8_adv_write_manifest_st(root, 'bad-dtype', golden_json, {}, [
		Exlr8AdvTensor{
			name:  'vocab.norm.weight'
			dtype: 'F16'
			shape: [i64(128)]
			data:  []u8{len: 256}
		},
	])!
	exlr8_adv_expect_safetensors_err(bad_dtype_path, 'wrong dtype')
	bad_shape_path := exlr8_adv_write_manifest_st(root, 'bad-shape', golden_json, {}, [
		Exlr8AdvTensor{
			name:  'vocab.norm.weight'
			dtype: 'F32'
			shape: [i64(64)]
			data:  []u8{len: 256}
		},
	])!
	exlr8_adv_expect_safetensors_err(bad_shape_path, 'wrong shape')
	mut nan_f32 := exlr8_adv_f32_bytes([]f32{len: 128, init: f32(1.0)})
	nan_f32[3] = u8(0x7f)
	nan_f32[2] = u8(0xc0)
	bad_nan_path := exlr8_adv_write_manifest_st(root, 'bad-nan', golden_json, {}, [
		Exlr8AdvTensor{
			name:  'vocab.norm.weight'
			dtype: 'F32'
			shape: [i64(128)]
			data:  nan_f32
		},
	])!
	exlr8_adv_expect_safetensors_err(bad_nan_path, 'NaN overlay')
	mut inf_f16 := []u8{len: base_expert_svh.data.len}
	inf_f16[0] = u8(0x00)
	inf_f16[1] = u8(0x7c)
	bad_inf_path := exlr8_adv_write_manifest_st(root, 'bad-inf', golden_json, {}, [
		Exlr8AdvTensor{
			name:  'experts.L000.k0p5.gate.svh'
			dtype: 'F16'
			shape: [i64(2), i64(128)]
			data:  inf_f16
		},
	])!
	exlr8_adv_expect_safetensors_err(bad_inf_path, 'Inf overlay')

	// Header/manifest identity mismatches and requires gate.
	bad_name_path := exlr8_adv_write_manifest_st(root, 'bad-name', golden_json, {
		'name': 'other'
	}, [])!
	exlr8_adv_expect_safetensors_err(bad_name_path, 'header name mismatch')
	bad_set_path := exlr8_adv_write_manifest_st(root, 'bad-set', golden_json, {
		'set_id': 'other-set'
	}, [])!
	exlr8_adv_expect_safetensors_err(bad_set_path, 'set_id mismatch')
	no_name_json := golden_json.replace('"name": "golden",', '')
	bad_absent_name := exlr8_adv_write_manifest_st(root, 'bad-absent-name', no_name_json, {
		'name': 'golden'
	}, [])!
	exlr8_adv_expect_safetensors_err(bad_absent_name, 'header name without manifest.name')
	no_req_json := '{"format":"exlr8-v4-manifest","name":"noreq","layers":{"0":{"gate":[[0.5],[1.25]],"up":[[0.75],[1.5]],"down":["mxfp4",5.5],"shared":{"gate":[6],"up":[5],"down":"fp8b32"}}},"dense":{"0":{"q_proj":3}}}'
	bad_req_path := exlr8_adv_write_manifest_st(root, 'bad-noreq', no_req_json, {}, [])!
	exlr8_adv_expect_safetensors_err(bad_req_path, 'v4 manifest without requires')

	// Bundled TP slices: valid metadata + tensor accepted; malformed metadata or
	// shape refused.
	slice_chan := Exlr8AdvTensor{
		name:  'slices.tp2.k4.rank0.L000.chan'
		dtype: 'F16'
		shape: [i64(2), i64(3), i64(128)]
		data:  []u8{len: 2 * 3 * 128 * 2}
	}
	slice_block := Exlr8AdvTensor{
		name:  'slices.tp2.k4.rank0.L000.block'
		dtype: 'F16'
		shape: [i64(3), i64(3), i64(1)]
		data:  []u8{len: 3 * 3 * 2}
	}
	slice_meta := '{"tp2/k4/rank0":{"tp":"2","rank":"0","k":"4"}}'
	ok_slice_path := exlr8_adv_write_manifest_st(root, 'slices-ok', golden_json, {
		'slices': slice_meta
	}, [slice_chan, slice_block])!
	mut ms := exlr8.exlr8_manifest_load_safetensors(ok_slice_path) or { panic(err) }
	assert ms.qheal.len == 0
	// Runtime build must fail closed on bundled slices rather than ignore them
	// and serve the base index weights.
	mut slice_runtime_failed := false
	exlr8.exlr8_build_model_manifest(root, 'slices-ok') or {
		slice_runtime_failed = true
		assert err.msg().contains('EXLR8')
		assert err.msg().contains('slice')
		assert err.msg().contains('unsupported')
		manifest.ModelManifest{}
	}
	assert slice_runtime_failed
	no_meta_slice_path := exlr8_adv_write_manifest_st(root, 'slices-nometa', golden_json, {}, [
		slice_chan,
	])!
	exlr8_adv_expect_safetensors_err(no_meta_slice_path, 'slices tensor without metadata')
	bad_slice_shape_path := exlr8_adv_write_manifest_st(root, 'slices-shape', golden_json, {
		'slices': slice_meta
	}, [
		Exlr8AdvTensor{
			name:  'slices.tp2.k4.rank0.L000.chan'
			dtype: 'F16'
			shape: [i64(1), i64(3), i64(128)]
			data:  []u8{len: 3 * 128 * 2}
		},
	])!
	exlr8_adv_expect_safetensors_err(bad_slice_shape_path, 'slice tensor shape mismatch')
	bad_slice_meta_path := exlr8_adv_write_manifest_st(root, 'slices-badkey', golden_json, {
		'slices': '{"tp2/k4/rank2":{"tp":"2","rank":"2","k":"4"}}'
	}, [slice_chan])!
	exlr8_adv_expect_safetensors_err(bad_slice_meta_path, 'slice metadata rank >= tp')
	bad_slice_id_path := exlr8_adv_write_manifest_st(root, 'slices-badid', golden_json, {
		'slices': '{"tp2/k4/rank0":{"tp":"4","rank":"0","k":"4"}}'
	}, [slice_chan])!
	exlr8_adv_expect_safetensors_err(bad_slice_id_path, 'slice metadata tp mismatch')
	empty_slice_meta_path := exlr8_adv_write_manifest_st(root, 'slices-empty', golden_json, {
		'slices': '{"tp2/k4/rank0":{"tp":"2","rank":"0","k":"4"}}'
	}, [])!
	exlr8_adv_expect_safetensors_err(empty_slice_meta_path, 'slice metadata without tensors')
	_ = qh_path
}

fn test_exlr8_expert_headers_and_codebooks_through_decode_session() {
	// Codebook metadata tamper fixtures exercised through the real decode
	// session (tensor names select mcg/pmcgx; metadata disagrees).
	root := exlr8_adv_stage('cbtxt') or { panic(err) }
	defer {
		os.rmdir_all(root) or {}
	}
	bad_text := os.read_file(os.join_path(os.dir(@FILE), '..', 'loader', 'exlr8_vectors', 'negative',
		'bad_codebook_text.k2.safetensors'))!
	os.write_file(os.join_path(root, 'experts', 'exlr8-layer-000.k2.safetensors'), bad_text)!
	exlr8_adv_update_hash(root, 'experts/exlr8-layer-000.k2.safetensors')!
	mm := exlr8.exlr8_build_model_manifest(root, 'allwidths')!
	mut s := exlr8.exlr8_decode_session_open_named(root, &mm, 'allwidths')!
	mut failed := false
	s.decode_f32('model.layers.0.mlp.experts.0.up_proj.weight') or { failed = true }
	assert failed, 'decode session must reject expert file whose codebook metadata disagrees with tensor names'

	root2 := exlr8_adv_stage('cbmult') or { panic(err) }
	defer {
		os.rmdir_all(root2) or {}
	}
	bad_mult := os.read_file(os.join_path(os.dir(@FILE), '..', 'loader', 'exlr8_vectors', 'negative',
		'bad_codebook_mult.k4p5.safetensors'))!
	os.write_file(os.join_path(root2, 'experts', 'exlr8-layer-000.k4p5.safetensors'), bad_mult)!
	exlr8_adv_update_hash(root2, 'experts/exlr8-layer-000.k4p5.safetensors')!
	mm2 := exlr8.exlr8_build_model_manifest(root2, 'allwidths')!
	mut s2 := exlr8.exlr8_decode_session_open_named(root2, &mm2, 'allwidths')!
	mut failed2 := false
	s2.decode_f32('model.layers.0.mlp.shared_experts.gate_proj.weight') or { failed2 = true }
	assert failed2, 'decode session must reject pmcgx metadata missing its second multiplier'

	// Header metadata mutation sweep on the k0p5 trellis file (golden gate e0).
	// Each case opens a fresh session and decodes the affected expert.
	cases := [
		['k-mismatch', 'exlr8-layer-000.k0p5.safetensors', 'k', '2'],
		['layer-mismatch', 'exlr8-layer-000.k0p5.safetensors', 'layer', '1'],
		['gate-order', 'exlr8-layer-000.k0p5.safetensors', 'gate_up_order', 'item128'],
		['down-order', 'exlr8-layer-000.k0p5.safetensors', 'down_order', 'grouped'],
		['format-bad', 'exlr8-layer-000.k0p5.safetensors', 'format', 'exlr8-v9'],
		['scheme-bad', 'exlr8-layer-000.k0p5.safetensors', 'scheme', 'exlr8-unknown-v4'],
		['codebook-bad', 'exlr8-layer-000.k0p5.safetensors', 'codebook', 'pmcgx V2 L20 0xCBAC1FED, E4M3 rounding'],
		['codebook-mix', 'exlr8-layer-000.k0p5.safetensors', 'codebook', 'mix'],
		['index-file', 'exlr8-layer-000.k0p5.safetensors', 'index_file', 'other.index.safetensors'],
	]
	for c in cases {
		tag := c[0]
		fname := c[1]
		key := c[2]
		val := c[3]
		case_root := exlr8_adv_stage('hdr-${tag}') or { panic(err) }
		defer {
			os.rmdir_all(case_root) or {}
		}
		rel := 'experts/${fname}'
		path := os.join_path(case_root, rel)
		loaded_meta, ts := exlr8_adv_load_tensors(path)!
		mut meta := loaded_meta.clone()
		meta[key] = val
		exlr8_adv_rewrite_file(case_root, rel, meta, ts, false)!
		case_mm := exlr8.exlr8_build_model_manifest(case_root, 'golden')!
		mut cs := exlr8.exlr8_decode_session_open_named(case_root, &case_mm, 'golden')!
		mut cfailed := false
		cs.decode_f32('model.layers.0.mlp.experts.0.gate_proj.weight') or { cfailed = true }
		assert cfailed, 'expert header mutation ${tag} must fail decode'
	}
	// Missing/wrong codebook metadata for non-mcg.
	for c in [['codebook-absent', ''], ['codebook-nonmcg-on-mcg', 'mcg-nope']] {
		tag := c[0]
		val := c[1]
		case_root := exlr8_adv_stage('hdr-${tag}') or { panic(err) }
		defer {
			os.rmdir_all(case_root) or {}
		}
		rel := 'experts/exlr8-layer-000.k0p5.safetensors'
		path := os.join_path(case_root, rel)
		loaded_meta, ts := exlr8_adv_load_tensors(path)!
		mut nm := map[string]string{}
		for k, v in loaded_meta {
			if k != 'codebook' {
				nm[k] = v
			}
		}
		if tag == 'codebook-nonmcg-on-mcg' {
			// mcg header with mismatched codebook metadata text on the k2 file.
			continue
		}
		exlr8_adv_rewrite_file(case_root, rel, nm, ts, false)!
		case_mm := exlr8.exlr8_build_model_manifest(case_root, 'golden')!
		mut cs := exlr8.exlr8_decode_session_open_named(case_root, &case_mm, 'golden')!
		mut cfailed := false
		cs.decode_f32('model.layers.0.mlp.experts.0.gate_proj.weight') or { cfailed = true }
		assert cfailed
	}
	// v4 feature codebook in an exlr8-v2 file must be refused.
	v2_root := exlr8_adv_stage('hdr-v2') or { panic(err) }
	defer {
		os.rmdir_all(v2_root) or {}
	}
	v2_rel := 'experts/exlr8-layer-000.k0p5.safetensors'
	loaded_v2_meta, v2_ts := exlr8_adv_load_tensors(os.join_path(v2_root, v2_rel))!
	mut v2_meta := loaded_v2_meta.clone()
	v2_meta['format'] = exlr8.exlr8_format_v2
	v2_meta.delete('scheme')
	exlr8_adv_rewrite_file(v2_root, v2_rel, v2_meta, v2_ts, false)!
	v2_mm := exlr8.exlr8_build_model_manifest(v2_root, 'golden')!
	mut v2s := exlr8.exlr8_decode_session_open_named(v2_root, &v2_mm, 'golden')!
	mut v2failed := false
	v2s.decode_f32('model.layers.0.mlp.experts.0.gate_proj.weight') or { v2failed = true }
	assert v2failed, 'v4 codebook in exlr8-v2 expert file must be refused'

	// Native store header mutations (golden expert 0 down = mxfp4).
	ncases := [
		['native-layer', 'exlr8-layer-000.mxfp4.safetensors', 'layer', '1'],
		['native-order', 'exlr8-layer-000.mxfp4.safetensors', 'gate_up_order', 'item128'],
		['native-downorder', 'exlr8-layer-000.mxfp4.safetensors', 'down_order', 'grouped'],
		['native-store', 'exlr8-layer-000.mxfp4.safetensors', 'store', 'fp8b32'],
		['native-pad', 'exlr8-layer-000.mxfp4.safetensors', 'pad_halves', 'true'],
		['native-format', 'exlr8-layer-000.mxfp4.safetensors', 'format', 'exlr8-v9'],
		['native-scheme', 'exlr8-layer-000.mxfp4.safetensors', 'scheme', 'exlr8-bad-v4'],
	]
	for c in ncases {
		tag := c[0]
		fname := c[1]
		key := c[2]
		val := c[3]
		case_root := exlr8_adv_stage('hdr-${tag}') or { panic(err) }
		defer {
			os.rmdir_all(case_root) or {}
		}
		rel := 'experts/${fname}'
		path := os.join_path(case_root, rel)
		loaded_meta, ts := exlr8_adv_load_tensors(path)!
		mut meta := loaded_meta.clone()
		meta[key] = val
		exlr8_adv_rewrite_file(case_root, rel, meta, ts, false)!
		case_mm := exlr8.exlr8_build_model_manifest(case_root, 'golden')!
		mut cs := exlr8.exlr8_decode_session_open_named(case_root, &case_mm, 'golden')!
		mut cfailed := false
		cs.decode_f32('model.layers.0.mlp.experts.0.down_proj.weight') or { cfailed = true }
		assert cfailed, 'native store header mutation ${tag} must fail decode'
	}
	// Native store shape violation: drop a required routed tensor.
	shape_root := exlr8_adv_stage('hdr-nshape') or { panic(err) }
	defer {
		os.rmdir_all(shape_root) or {}
	}
	srel := 'experts/exlr8-layer-000.mxfp4.safetensors'
	loaded_smeta, sts := exlr8_adv_load_tensors(os.join_path(shape_root, srel))!
	mut smeta := loaded_smeta.clone()
	mut kept := []Exlr8AdvTensor{}
	for t in sts {
		if t.name != 'mxfp4.gate' {
			kept << t
		}
	}
	exlr8_adv_rewrite_file(shape_root, srel, smeta, kept, false)!
	sm := exlr8.exlr8_build_model_manifest(shape_root, 'golden')!
	mut ss := exlr8.exlr8_decode_session_open_named(shape_root, &sm, 'golden')!
	mut sfailed := false
	ss.decode_f32('model.layers.0.mlp.experts.0.down_proj.weight') or { sfailed = true }
	assert sfailed
}

fn exlr8_adv_manifest_with_plan(name string, gate_json string, up_json string, down_json string, shared_json string) string {
	return '{"format":"exlr8-v4-manifest","name":"${name}","version":"1.0","set_id":"synthetic-set-1","layers":{"0":{"gate":${gate_json},"up":${up_json},"down":${down_json},"shared":${shared_json}}},"dense":{"0":{"q_proj":3}},"requires":{"trellis":["k0p5 pmcgx","k0p75 q7x","k1p25 q7x","k1p5 pmul1x","k5 pmul1x","k5p5 pmcgx-f16","k6 mcg-f16"],"stores":["fp8b32","mxfp4"],"mixing":"width"}}'
}

fn test_exlr8_width_plan_and_manifest_build_validation() {
	root := exlr8_adv_stage('plan') or { panic(err) }
	defer {
		os.rmdir_all(root) or {}
	}
	// Short/long row plans: U=1 in the index, manifest rows have 2 units.
	bad_rows := exlr8_adv_manifest_with_plan('badrows', '[[0.5,0.5],[1.25,1.25]]', '[[0.75,0.75],[1.5,1.5]]', '["mxfp4",5.5]', '{"gate":[6,6],"up":[5,5],"down":"fp8b32"}')
	os.write_file(os.join_path(root, 'manifests', 'exlr8-manifest-badrows.json'), bad_rows)!
	exlr8_adv_update_hash(root, 'manifests/exlr8-manifest-badrows.json')!
	// Manifest build must fail closed on row length mismatch.
	mut build_failed := false
	exlr8.exlr8_build_model_manifest(root, 'badrows') or { build_failed = true }
	assert build_failed, 'manifest build must reject rows whose length != U'
	// Decode session (opened with a valid tensor index) must refuse row length
	// mismatch instead of clamping/replicating.
	mm := exlr8.exlr8_build_model_manifest(root, 'golden')!
	mut s := exlr8.exlr8_decode_session_open_named(root, &mm, 'badrows')!
	mut dec_failed := false
	s.decode_f32('model.layers.0.mlp.experts.0.gate_proj.weight') or { dec_failed = true }
	assert dec_failed, 'decode session must refuse manifest gate row length != U'
	mut sh_failed := false
	s.decode_f32('model.layers.0.mlp.shared_experts.up_proj.weight') or { sh_failed = true }
	assert sh_failed, 'decode session must refuse manifest shared row length != U'

	// Plan token validation against the layer index width/store sets.
	token_cases := [
		['bad-gate-store', '[["fp8b32"],["fp8b32"]]', '[[0.75],[1.5]]', '["mxfp4",5.5]', '{"gate":[6],"up":[5],"down":"fp8b32"}'],
		['bad-down-store', '[[0.5],[1.25]]', '[[0.75],[1.5]]', '["fp8b32","fp8b32"]', '{"gate":[6],"up":[5],"down":"fp8b32"}'],
		['bad-shared-store', '[[0.5],[1.25]]', '[[0.75],[1.5]]', '["mxfp4",5.5]', '{"gate":["k0p5"],"up":[5],"down":"mxfp4"}'],
	]
	for c in token_cases {
		tag := c[0]
		txt := exlr8_adv_manifest_with_plan(tag, c[1], c[2], c[3], c[4])
		os.write_file(os.join_path(root, 'manifests', 'exlr8-manifest-${tag}.json'), txt)!
		mut failed := false
		exlr8.exlr8_build_model_manifest(root, tag) or { failed = true }
		assert failed, 'manifest build must reject ${tag}'
	}
}

fn test_exlr8_bounded_metadata_and_slice_cap() {
	mut failed := false
	exlr8.exlr8_meta_int({'x': '2147483648'}, 'x', 0) or { failed = true }
	assert failed, 'metadata int > INT_MAX must be rejected'
	failed = false
	exlr8.exlr8_meta_int({'x': '999999999999999999999999'}, 'x', 0) or { failed = true }
	assert failed, 'overflowing metadata int must be rejected'
	failed = false
	exlr8.exlr8_meta_int({'x': '-5'}, 'x', 0) or { failed = true }
	assert failed, 'negative metadata int must be rejected'
	failed = false
	exlr8.exlr8_meta_int({'x': '12ab'}, 'x', 0) or { failed = true }
	assert failed, 'non-integer metadata int must be rejected'
	assert exlr8.exlr8_meta_int({'x': '128'}, 'x', 0)! == 128
	assert exlr8.exlr8_meta_int({}, 'x', 7)! == 7

	// Huge index metadata dims must fail closed before any cast/allocation.
	for c in [['hidden-big', 'hidden_size', '2147483520'], ['hidden-over', 'hidden_size', '9999999999'],
		['inter-over', 'moe_intermediate_size', '99999999999'], ['experts-over', 'n_routed_experts', '99999999999']] {
		tag := c[0]
		key := c[1]
		val := c[2]
		root := exlr8_adv_stage('meta-${tag}') or { panic(err) }
		defer {
			os.rmdir_all(root) or {}
		}
		path := os.join_path(root, 'experts', 'exlr8-layer-000.index.safetensors')
		loaded_meta, ts := exlr8_adv_load_tensors(path)!
		mut meta := loaded_meta.clone()
		meta[key] = val
		exlr8_adv_write_st(path, meta, ts, false)!
		mut mfail := false
		exlr8.exlr8_expert_index_load(path) or { mfail = true }
		assert mfail, 'index metadata ${tag} must be rejected'
	}

	// exlr8_dec_slice refuses len > INT_MAX (2 GiB cap) before any cast/read.
	fake_header := manifest.SafetensorsFile{
		path:        '/nonexistent/exlr8-slice-cap.safetensors'
		data_offset: u64(0)
		tensors:     {
			't': manifest.TensorMeta{
				name:   't'
				dtype:  'U8'
				shape:  [i64(0x80000010)]
				offset: u64(0)
				length: u64(0x80000010)
			}
		}
	}
	mut cap_failed := false
	exlr8.exlr8_dec_slice(&fake_header, 't', i64(0), i64(0x80000000)) or { cap_failed = true }
	assert cap_failed, 'slice read above 2 GiB must be refused'
}

fn test_exlr8_release_hashes_verify_all_artifacts_on_open() {
	root := exlr8_adv_stage('hash') or { panic(err) }
	defer {
		os.rmdir_all(root) or {}
	}
	mm := exlr8.exlr8_build_model_manifest(root, 'golden')!
	mut s := exlr8.exlr8_decode_session_open_named(root, &mm, 'golden')!
	_ = s.decode_f32('model.layers.0.q_proj')!
	// Tampered/truncated expert trellis/store, dense, and manifest artifacts
	// must each fail the production open path.
	mut checked := 0
	for rel in ['experts/exlr8-layer-000.k0p5.safetensors',
		'experts/exlr8-layer-000.mxfp4.safetensors',
		'dense/exlr8-dense-000.safetensors',
		'manifests/exlr8-manifest-golden.json'] {
		path := os.join_path(root, rel)
		orig := os.read_file(path)!
		mut tampered := orig.bytes()
		tampered[tampered.len / 2] = tampered[tampered.len / 2] ^ u8(0xff)
		os.write_file(path, tampered.bytestr())!
		mut failed := false
		exlr8.exlr8_decode_session_open_named(root, &mm, 'golden') or { failed = true }
		assert failed, 'tampered ${rel} must fail production open hash verification'
		os.write_file(path, orig)!
		// Truncated file likewise fails.
		os.write_file(path, orig[..orig.len / 2])!
		failed = false
		exlr8.exlr8_decode_session_open_named(root, &mm, 'golden') or { failed = true }
		assert failed, 'truncated ${rel} must fail production open hash verification'
		os.write_file(path, orig)!
		checked++
	}
	assert checked == 4
	// Missing sidecar fails closed.
	side := os.join_path(root, 'hashes', 'exlr8-layer-000.k5p5.safetensors.sha256')
	side_raw := os.read_file(side)!
	os.rm(side)!
	mut no_side_failed := false
	exlr8.exlr8_decode_session_open_named(root, &mm, 'golden') or { no_side_failed = true }
	assert no_side_failed, 'missing expert hash sidecar must fail open'
	os.write_file(side, side_raw)!
	// Restored release still opens.
	exlr8.exlr8_decode_session_open_named(root, &mm, 'golden')!
}

fn test_exlr8_tp_slice_release_and_vision_fail_closed() {
	// A release that ships index-slices/ requires TP slice substitution; the
	// runtime never applies them, so loading must fail closed instead of
	// silently serving the base full index files.
	slice_root := exlr8_adv_stage('tp_slice_dir') or { panic(err) }
	defer {
		os.rmdir_all(slice_root) or {}
	}
	slice_rel := 'index-slices/tp2/k4/rank0.safetensors'
	slice_path := os.join_path(slice_root, slice_rel)
	os.mkdir_all(os.dir(slice_path))!
	os.write_file(slice_path, 'synthetic slice placeholder')!
	mut slice_dir_err := ''
	_ = exlr8.exlr8_build_model_manifest(slice_root, 'golden') or {
		slice_dir_err = err.msg()
		manifest.ModelManifest{}
	}
	assert slice_dir_err.contains('EXLR8')
	assert slice_dir_err.contains('slice')
	assert slice_dir_err.contains('unsupported')

	// Vision weights are not served by the EXLR8 runtime; reject both config
	// vision declarations and vision-prefixed tensor names explicitly.
	vision_root := exlr8_adv_stage('vision_cfg') or { panic(err) }
	defer {
		os.rmdir_all(vision_root) or {}
	}
	cfg_path := os.join_path(vision_root, 'config.json')
	cfg_raw := os.read_file(cfg_path)!
	os.write_file(cfg_path, cfg_raw.replace('{', '{"vision_encoder":{"hidden_size":16},'))!
	mut vision_cfg_err := ''
	_ = exlr8.exlr8_build_model_manifest(vision_root, 'golden') or {
		vision_cfg_err = err.msg()
		manifest.ModelManifest{}
	}
	assert vision_cfg_err.contains('EXLR8')
	assert vision_cfg_err.contains('vision')

	mut vision_tensors := map[string]manifest.TensorMeta{}
	vision_tensors['visual.patch_embed.weight'] = manifest.TensorMeta{
		name: 'visual.patch_embed.weight'
	}
	mut vision_tensor_err := ''
	exlr8.exlr8_reject_vision_tensors(vision_tensors) or {
		vision_tensor_err = err.msg()
	}
	assert vision_tensor_err.contains('EXLR8')
	assert vision_tensor_err.contains('vision')
}

fn test_exlr8_and_fitq_hardening_regression_guards() ! {
	// 1. exlr8_manifest_find canonical confinement & traversal rejection.
	root := exlr8_adv_stage('confine')!
	defer {
		os.rmdir_all(root) or {}
	}
	outside := os.join_path(os.temp_dir(), 'es_outside_manifest_${os.getpid()}.json')
	os.write_file(outside, '{"format":"exlr8-v4-manifest"}')!
	defer {
		os.rm(outside) or {}
	}
	for bad_name in [outside, '../outside.json', 'sub/golden.json', 'a\\b.json', '..'] {
		mut failed := false
		_ = exlr8.exlr8_manifest_find(root, bad_name) or {
			failed = true
			''
		}
		assert failed, 'exlr8_manifest_find must reject ${bad_name}'
	}
	// Symlink inside manifests/ pointing outside root must be rejected.
	link_path := os.join_path(root, 'manifests', 'exlr8-manifest-escape.json')
	os.symlink(outside, link_path)!
	mut sym_failed := false
	_ = exlr8.exlr8_manifest_find(root, 'escape') or {
		sym_failed = true
		''
	}
	assert sym_failed, 'exlr8_manifest_find must reject symlink escaping root'
	os.rm(link_path) or {}
	// Root-level safetensors manifest resolves m.root to root (not os.dir(root)).
	src_st := os.join_path(root, 'manifests', 'exlr8-manifest-golden.json')
	assert os.is_file(src_st)
	root_st := os.join_path(root, 'exlr8-manifest-rootonly.safetensors')
	st_meta := {
		'format':   exlr8.exlr8_manifest_v4_format
		'manifest': os.read_file(src_st)!
	}
	exlr8_adv_write_st(root_st, st_meta, []Exlr8AdvTensor{}, false)!
	loaded_root_st := exlr8.exlr8_manifest_load_safetensors(root_st)!
	assert loaded_root_st.root == os.real_path(root), 'root-level manifest root=${loaded_root_st.root}'

	// 2. PleTable u64 wrap-around guard in read_row_bytes and shard_row_ptr.
	mut pt := ple.PleTable{
		fitq_backed: true
		fitq_rows:   []u8{len: 64}
		row_bytes:   16
	}
	mut ple_wrap := false
	_ = pt.read_row_bytes(~u64(0) - u64(4), 16) or {
		ple_wrap = true
		[]u8{}
	}
	assert ple_wrap, 'PleTable.read_row_bytes must reject u64 wrap-around'

	// 3. exlr8_dec_check_f32 rejects NaN and +-Inf, accepts finite.
	exlr8.exlr8_dec_check_f32([f32(0.0), f32(-1.5), f32(448.0)], 'ok')!
	for bad_v in [f32(math.nan()), f32(math.inf(1)), f32(math.inf(-1))] {
		mut nf := false
		exlr8.exlr8_dec_check_f32([f32(1.0), bad_v], 'bad') or { nf = true }
		assert nf, 'exlr8_dec_check_f32 must reject non-finite value'
	}

	// 4. Checked arithmetic guards (u64/int overflow).
	mut ov_err := false
	_ = exlr8.exlr8_dense_tensor_elems(manifest.TensorMeta{ shape: [i64(1) << 40, i64(1) << 40] }) or {
		ov_err = true
		u64(0)
	}
	assert ov_err, 'exlr8_dense_tensor_elems must reject u64 overflow'
	ov_err = false
	_ = exlr8.exlr8_tiles_out_major([], 4, 65536, 65536, .mcg) or {
		ov_err = true
		[]f32{}
	}
	assert ov_err, 'exlr8_tiles_out_major must reject int overflow dims'
	ov_err = false
	_ = exlr8.exlr8_reconstruct_f32([], 65536, 65536, [], []) or {
		ov_err = true
		[]f32{}
	}
	assert ov_err, 'exlr8_reconstruct_f32 must reject int overflow dims'
	ov_err = false
	_ = exlr8.exlr8_transpose_f32([], 65536, 65536) or {
		ov_err = true
		[]f32{}
	}
	assert ov_err, 'exlr8_transpose_f32 must reject int overflow dims'
	ov_err = false
	if _, _, _ := fitq.fitq_checked_2d_dims([i64(65536), i64(65536)], 'big') {
		ov_err = false
	} else {
		ov_err = true
	}
	assert ov_err, 'fitq_checked_2d_dims must reject > INT_MAX product'

	// 5. exlr8_release_discover accepts 3-segment index-slices/tpN/<store>/rankR.safetensors
	// and rejects 4-segment paths.
	slice_root := exlr8_adv_stage('slice3')!
	defer {
		os.rmdir_all(slice_root) or {}
	}
	os.mkdir_all(os.join_path(slice_root, 'index-slices', 'tp2', 'k4'))!
	os.write_file(os.join_path(slice_root, 'index-slices', 'tp2', 'k4', 'rank0.safetensors'), '')!
	rel3 := exlr8.exlr8_release_discover(slice_root)!
	assert rel3.index_slice_files.len == 1 && rel3.index_slice_files[0] == 'tp2/k4/rank0.safetensors'
	os.mkdir_all(os.join_path(slice_root, 'index-slices', 'tp2', 'extra', 'k4'))!
	os.write_file(os.join_path(slice_root, 'index-slices', 'tp2', 'extra', 'k4', 'rank0.safetensors'), '')!
	mut bad_arity := false
	_ = exlr8.exlr8_release_discover(slice_root) or {
		bad_arity = true
		exlr8.Exlr8Release{}
	}
	assert bad_arity, 'exlr8_release_discover must reject 4-segment index-slice path'

	// 6. exlr8_name_width & exlr8_legacy_width_to_k4 bounds.
	mut w_err := false
	_ = exlr8.exlr8_name_width('k99999999999999') or {
		w_err = true
		0
	}
	assert w_err, 'exlr8_name_width must reject huge width'
	for bad_lw in [i64(-13), i64(7), i64(1) << 40] {
		mut lw_err := false
		_ = exlr8.exlr8_legacy_width_to_k4(bad_lw) or {
			lw_err = true
			0
		}
		assert lw_err, 'exlr8_legacy_width_to_k4 must reject ${bad_lw}'
	}

	// 7. exlr8_expert_validate_unit_bounds u64 overflow check.
	overflow_hdr := manifest.SafetensorsFile{
		path:        'synthetic'
		data_offset: ~u64(0) - u64(4)
		tensors:     {
			't': manifest.TensorMeta{
				name:   't'
				offset: u64(16)
				length: u64(16)
			}
		}
	}
	mut ub_err := false
	exlr8.exlr8_expert_validate_unit_bounds(&overflow_hdr, 't', 0, 8) or { ub_err = true }
	assert ub_err, 'exlr8_expert_validate_unit_bounds must reject u64 overflow'

	// 8. exlr8_rel_walk skips symlinks escaping root.
	walk_dir := os.join_path(os.temp_dir(), 'es_walk_${os.getpid()}')
	os.rmdir_all(walk_dir) or {}
	os.mkdir_all(walk_dir)!
	defer {
		os.rmdir_all(walk_dir) or {}
	}
	os.write_file(os.join_path(walk_dir, 'inside.txt'), 'ok')!
	os.symlink(outside, os.join_path(walk_dir, 'escape.txt'))!
	walked := exlr8.exlr8_rel_walk(walk_dir, '')
	assert walked == ['inside.txt'], 'exlr8_rel_walk must skip escaping symlinks, got ${walked}'

	// 9. fitq_validate_source_files rejects symlink escaping folder.
	sf_dir := os.join_path(os.temp_dir(), 'es_fitq_sf_${os.getpid()}')
	os.rmdir_all(sf_dir) or {}
	os.mkdir_all(sf_dir)!
	defer {
		os.rmdir_all(sf_dir) or {}
	}
	os.symlink(outside, os.join_path(sf_dir, 'config.json'))!
	fake_fitq := fitq.FitqFile{
		folder:           sf_dir
		has_source_files: true
		source_files:     {
			'config.json': fitq.FitqSourceFile{
				bytes:  u64(os.file_size(outside))
				sha256: '0000000000000000000000000000000000000000000000000000000000000000'
			}
		}
	}
	mut sf_err := ''
	fitq.fitq_validate_source_files(&fake_fitq) or { sf_err = err.msg() }
	assert sf_err.contains('symlink resolves outside'), 'expected symlink confinement error, got: ${sf_err}'
}
