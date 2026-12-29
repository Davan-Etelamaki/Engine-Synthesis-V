module runtime

// Scope: FITQ loader hook integration (PLE ngram table, standalone drafter). Targets: load_ple_metadata_fitq,
// fitq_ple_prefix, fitq_manifest_is_fitq, load_fitq_drafter_manifest, fitq_check_drafter. Invariants:
// valid FITQ containers backed by exact tensors load through the production paths and reject mismatches.

import crypto.sha256
import loader.fitq
import loader.manifest
import loader.ple
import os

struct HooksSpec {
	name  string
	dtype string
	shape []i64
	data  []u8
	role  string
}

fn hooks_tensor_json(s HooksSpec, off u64) string {
	mut sh := []string{}
	for d in s.shape {
		sh << '${d}'
	}
	return '{"dtype":"${s.dtype}","kind":"exact","layer":-1,"parts":{"data":[${off},${s.data.len}]},"role":"${s.role}","shape":[${sh.join(',')}]}'
}

fn hooks_write_exact_fitq(path string, names_json string, meta_extra string, specs []HooksSpec) ! {
	mut payload := []u8{}
	mut ent := []string{}
	mut ts_ent := []string{}
	mut ordered := specs.clone()
	ordered.sort(a.name < b.name)
	for s in ordered {
		if payload.len > 0 {
			pad := (64 - payload.len % 64) % 64
			for _ in 0 .. pad {
				payload << u8(0)
			}
		}
		off := u64(payload.len)
		payload << s.data
		ent << '"${s.name}":${hooks_tensor_json(s, off)}'
		ts_ent << '"${s.name}":"${sha256.sum(s.data).hex()}"'
	}
	tensors_json := '{' + ent.join(',') + '}'
	ts_json := '{' + ts_ent.join(',') + '}'
	weights_sha := sha256.sum('{"tensor_sha256":${ts_json},"tensors":${tensors_json}}'.bytes()).hex()
	mut sig_buf := []string{len: 64, init: '0'}
	sig_placeholder := sig_buf.join('')
	text := '{"format":"FITQ","meta":{"names":${names_json},${meta_extra}"partial":null,"signature":"${sig_placeholder}","snapshot":"1.0","tensor_sha256":${ts_json},"weights_sha256":"${weights_sha}"},"tensors":${tensors_json},"version":1}'
	pad := (64 - (16 + text.len) % 64) % 64
	mut full := text + ' '.repeat(pad)
	sig := sha256.sum(text.bytes()).hex()
	idx := text.index('"signature":"') or { return error('signature placeholder missing') }
	mut final_hdr := text[..idx + '"signature":"'.len] + sig + text[idx + '"signature":"'.len + 64..] + ' '.repeat(pad)
	mut out := []u8{}
	out << 'FITQ'.bytes()
	out << [u8(1), 0, 0, 0]
	hl := u64(final_hdr.len)
	for i := 0; i < 8; i++ {
		out << u8((hl >> (i * 8)) & 0xff)
	}
	out << final_hdr.bytes()
	out << payload
	os.write_file(path, out.bytestr()) or { return error('write ${path}: ${err}') }
}

fn hooks_i64_bytes(vals []i64) []u8 {
	mut out := []u8{len: vals.len * 8}
	for i, v in vals {
		u := u64(v)
		for j := 0; j < 8; j++ {
			out[i * 8 + j] = u8((u >> (j * 8)) & 0xff)
		}
	}
	return out
}

fn hooks_f16_bytes(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		out[i * 2] = u8(v & 0xff)
		out[i * 2 + 1] = u8(v >> 8)
	}
	return out
}

fn hooks_vectors_dir() string {
	return os.join_path(os.dir(@FILE), '..', 'fitq_vectors')
}

fn test_fitq_ple_loader_decodes_table_rows() {
	tmp := os.join_path(os.temp_dir(), 'es_fitq_ple_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	config := '{"model_type":"qwen4_exp","hidden_size":8,"ple_embed_dim":4,"ngram_size":2,"heads_per_ngram":1}'
	os.write_file(os.join_path(tmp, 'config.json'), config) or { panic(err) }
	os.write_file(os.join_path(tmp, 'tokenizer.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(tmp, 'tokenizer_config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(tmp, 'fitq_stats.json'), '{"stats":{}}') or { panic(err) }
	row_data := hooks_f16_bytes([u16(0x3c00), u16(0x4000), u16(0x4200), u16(0x4400), u16(0x4500), u16(0x4600),
		u16(0x4700), u16(0x4800)])
	specs := [
		HooksSpec{
			name:  'ple.ple_embedding.head_offsets'
			dtype: 'I64'
			shape: [i64(2)]
			data:  hooks_i64_bytes([i64(0), i64(0)])
			role:  'ple'
		},
		HooksSpec{
			name:  'ple.ple_embedding.head_vocab_sizes'
			dtype: 'I64'
			shape: [i64(2)]
			data:  hooks_i64_bytes([i64(2), i64(2)])
			role:  'ple'
		},
		HooksSpec{
			name:  'ple.ple_embedding.layer_multipliers'
			dtype: 'I64'
			shape: [i64(2)]
			data:  hooks_i64_bytes([i64(1), i64(1)])
			role:  'ple'
		},
		HooksSpec{
			name:  'ple.ple_embedding.head_bias'
			dtype: 'F16'
			shape: [i64(2)]
			data:  hooks_f16_bytes([u16(0x3c00), u16(0x4000)])
			role:  'ple'
		},
		HooksSpec{
			name:  'ple.ple_embedding.ngram_embedding.shard_0.weight'
			dtype: 'F16'
			shape: [i64(2), i64(4)]
			data:  row_data
			role:  'ple'
		},
	]
	names_json := '{"embedding":"embed.weight","experts":"mlp.experts","head":"head.weight","layers":"layers."}'
	hooks_write_exact_fitq(os.join_path(tmp, 'model.fitq'), names_json, '', specs) or { panic(err) }

	mm := load_fitq_model_manifest_impl(tmp, false) or { panic(err) }
	assert mm.ple_path.ends_with('model.fitq')
	assert manifest.fitq_manifest_is_fitq(&mm)
	// PLE records must stay out of the weight-arena tensor index.
	if _ := mm.find_tensor('ple.ple_embedding.head_offsets') {
		panic('PLE metadata must not enter the weight tensor index')
	}
	if _ := mm.find_tensor('ple.ple_embedding.ngram_embedding.shard_0.weight') {
		panic('PLE shard must not enter the weight tensor index')
	}

	f := fitq.fitq_open_folder(tmp) or { panic(err) }
	assert ple.fitq_ple_prefix(&f) == 'ple.ple_embedding'
	mut pt := ple.new_ple_table('', 0, 16, false)
	pt.load_ple_metadata_fitq(&f, 2, 1, 4, 1) or { panic(err) }
	assert pt.metadata_loaded && pt.fitq_backed
	assert pt.total_rows == 2 && pt.rows_per_shard == 2
	assert pt.row_words == 4 && pt.row_bytes == 8
	assert pt.num_heads == 1 && pt.head_dim == 4
	assert pt.raw_f16 && !pt.raw_bf16
	assert pt.head_offsets == [i64(0), i64(0)]
	assert pt.head_vocab_sizes == [i64(2), i64(2)]
	assert pt.layer_multipliers == [i64(1), i64(1)]
	assert pt.head_bias_f16 == [u16(0x3c00), u16(0x4000)]
	assert pt.row_bytes == 8

	row0 := pt.fetch_shard_row(0) or { panic(err) }
	assert row0 == row_data[0..8]
	row1 := pt.fetch_shard_row(1) or { panic(err) }
	assert row1 == row_data[8..16]
	fb := []u8{len: 8}
	ptr := pt.shard_row_ptr(1, fb.data, fb.len) or { panic('missing FITQ PLE row pointer') }
	assert unsafe { u8(ptr[0]) } == row_data[8]
	mut oob_err := ''
	_ = pt.fetch_shard_row(2) or {
		oob_err = '${err}'
		[]u8{}
	}
	assert oob_err.contains('out of range')
	pt.close()
	assert pt.fitq_rows.len == 0
}

fn test_fitq_drafter_manifest_and_pairing() {
	tmp := os.join_path(os.temp_dir(), 'es_fitq_drafter_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	vec := hooks_vectors_dir()
	drafter_bytes := os.read_file(os.join_path(vec, 'drafter.fitq')) or { panic(err) }
	os.write_file(os.join_path(tmp, 'drafter.fitq'), drafter_bytes) or { panic(err) }
	os.write_file(os.join_path(tmp, 'config.json'),
		'{"num_hidden_layers":1,"hidden_size":64,"block_size":4}') or { panic(err) }

	df := fitq.fitq_open_folder(tmp) or { panic(err) }
	assert df.has_drafter
	m := load_fitq_drafter_manifest(tmp) or { panic(err) }
	assert manifest.fitq_manifest_is_fitq(&m)
	assert m.tensor_index.len > 0
	// Every non-signs record must be mapped with the decoded/exact length.
	for name in fitq.fitq_enumerate(&df) {
		info := fitq.fitq_tensor(&df, name) or { panic('missing ${name}') }
		if info.kind == .signs {
			assert m.find_tensor(name) == none
			continue
		}
		loc := m.find_tensor(name) or { panic('drafter manifest missing ${name}') }
		if info.kind == .exact {
			assert loc.meta.dtype == info.dtype
		} else {
			assert loc.meta.dtype == manifest.fitq_decoded_dtype
		}
	}

	// Pairing: golden drafter pairs with golden model file, not with rows file.
	target := fitq.fitq_open_file(os.join_path(vec, 'ends.fitq')) or { panic(err) }
	fitq.fitq_check_drafter(&df, &target) or { panic(err) }
	rows := fitq.fitq_open_file(os.join_path(vec, 'rows.fitq')) or { panic(err) }
	mut pair_err := ''
	fitq.fitq_check_drafter(&df, &rows) or {
		pair_err = '${err}'
		return
	}
	assert pair_err.contains('no meta.model')

	// Missing meta.drafter must fail closed as a drafter folder.
	no_drafter := os.join_path(os.temp_dir(), 'es_fitq_no_drafter_${os.getpid()}')
	os.mkdir_all(no_drafter) or { panic(err) }
	defer {
		os.rmdir_all(no_drafter) or {}
	}
	rb := os.read_file(os.join_path(vec, 'rows.fitq')) or { panic(err) }
	os.write_file(os.join_path(no_drafter, 'model.fitq'), rb) or { panic(err) }
	os.write_file(os.join_path(no_drafter, 'config.json'), '{}') or { panic(err) }
	mut nd_err := ''
	_ = load_fitq_drafter_manifest(no_drafter) or {
		nd_err = '${err}'
		manifest.ModelManifest{}
	}
	assert nd_err.contains('meta.drafter')
}

fn hooks_source_files_json(tmp string) !string {
	mut parts := []string{}
	for fname in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'fitq_stats.json'] {
		raw := os.read_file(os.join_path(tmp, fname))!
		parts << '"${fname}":{"bytes":${raw.len},"sha256":"${sha256.sum(raw.bytes()).hex()}"}'
	}
	return '{' + parts.join(',') + '}'
}

fn test_fitq_model_provenance_required_and_exact_dtypes() {
	tmp := os.join_path(os.temp_dir(), 'es_fitq_prov_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	cfg := '{"model_type":"qwen4_exp","architectures":["Qwen4ExpForCausalLM"],"hidden_size":4,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"head_dim":4,"intermediate_size":4,"vocab_size":8}'
	os.write_file(os.join_path(tmp, 'config.json'), cfg) or { panic(err) }
	os.write_file(os.join_path(tmp, 'tokenizer.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(tmp, 'tokenizer_config.json'), '{}') or { panic(err) }
	os.write_file(os.join_path(tmp, 'fitq_stats.json'), '{"stats":{}}') or { panic(err) }

	// Exact records for F32/BF16/F64/F16 keep their declared dtype and precision.
	mut f32_bytes := []u8{len: 8}
	u0 := u32(0x3fc00000) // 1.5
	u1 := u32(0xc0100000) // -2.25
	for j in 0 .. 4 {
		f32_bytes[j] = u8((u0 >> (j * 8)) & 0xff)
		f32_bytes[4 + j] = u8((u1 >> (j * 8)) & 0xff)
	}
	mut f64_bytes := []u8{len: 8}
	v64 := u64(0x3ff8000000000000) // 1.5
	for j in 0 .. 8 {
		f64_bytes[j] = u8((v64 >> (j * 8)) & 0xff)
	}
	specs := [
		HooksSpec{
			name:  'bias_f32'
			dtype: 'F32'
			shape: [i64(2)]
			data:  f32_bytes
			role:  'weight'
		},
		HooksSpec{
			name:  'bias_f64'
			dtype: 'F64'
			shape: [i64(1)]
			data:  f64_bytes
			role:  'weight'
		},
		HooksSpec{
			name:  'w_bf16'
			dtype: 'BF16'
			shape: [i64(2)]
			data:  [u8(0x80), u8(0x3f), u8(0x00), u8(0xc0)] // 1.0, -2.0
			role:  'weight'
		},
		HooksSpec{
			name:  'w_f16'
			dtype: 'F16'
			shape: [i64(2)]
			data:  hooks_f16_bytes([u16(0x3c00), u16(0x4000)])
			role:  'weight'
		},
	]
	names_json := '{"embedding":"embed.weight","experts":"mlp.experts","head":"head.weight","layers":"layers."}'

	// Container without meta.source_files / model.config_sha256 must be rejected
	// by the production folder validator.
	noprov_meta := '"model":{"model_type":"qwen4_exp","config_sha256":"${sha256.sum(cfg.bytes()).hex()}"},'
	hooks_write_exact_fitq(os.join_path(tmp, 'model.fitq'), names_json, noprov_meta, specs) or { panic(err) }
	mut msg := ''
	fitq_validate_model_folder(tmp) or { msg = err.msg() }
	assert msg.contains('meta.source_files'), 'missing source_files must fail closed, got: ${msg}'
	// Explicit test-fixture path still accepts unbound fixtures.
	fitq_validate_model_folder_impl(tmp, false) or { panic(err) }

	// Full provenance makes the production validator accept the folder.
	provenance := '"model":{"model_type":"qwen4_exp","config_sha256":"${sha256.sum(cfg.bytes()).hex()}"},"source_files":${hooks_source_files_json(tmp)!},'
	hooks_write_exact_fitq(os.join_path(tmp, 'model.fitq'), names_json, provenance, specs) or { panic(err) }
	f := fitq_validate_model_folder(tmp) or { panic(err) }
	assert f.has_source_files
	m := load_fitq_model_manifest(tmp) or { panic(err) }
	loc_f32 := m.find_tensor('bias_f32') or { panic('bias_f32 missing') }
	assert loc_f32.meta.dtype == 'F32'
	assert loc_f32.meta.length == 8
	loc_f64 := m.find_tensor('bias_f64') or { panic('bias_f64 missing') }
	assert loc_f64.meta.dtype == 'F64'
	assert loc_f64.meta.length == 8
	loc_bf16 := m.find_tensor('w_bf16') or { panic('w_bf16 missing') }
	assert loc_bf16.meta.dtype == 'BF16'
	assert loc_bf16.meta.length == 4
	loc_f16 := m.find_tensor('w_f16') or { panic('w_f16 missing') }
	assert loc_f16.meta.dtype == 'F16'
	assert loc_f16.meta.length == 4

	// Widened f32 reads decode FITQ exact records without the FITQ_DECODED rejection.
	mut sl := new_shard_loader(m, &DeviceArena{}, true)
	vals_f32 := sl.load_widened_f32('bias_f32') or { panic(err) }
	assert vals_f32.len == 2
	assert vals_f32[0] == f32(1.5) && vals_f32[1] == f32(-2.25)
	vals_f64 := sl.load_widened_f32('bias_f64') or { panic(err) }
	assert vals_f64.len == 1 && vals_f64[0] == f32(1.5)
	vals_bf16 := sl.load_widened_f32('w_bf16') or { panic(err) }
	assert vals_bf16.len == 2 && vals_bf16[0] == f32(1.0) && vals_bf16[1] == f32(-2.0)

	// A stats sidecar that no longer matches its hash-bound size/content fails.
	os.write_file(os.join_path(tmp, 'fitq_stats.json'), '{"stats":{"tampered":true}}') or { panic(err) }
	msg = ''
	fitq_validate_model_folder(tmp) or { msg = err.msg() }
	assert msg.contains('fitq_stats.json'), 'stats binding must be enforced, got: ${msg}'
}

fn hooks_ple_fixture(tag string, config string, offsets []i64, sizes []i64, lm []i64,
	extra_shard_shape []i64, extra_shard_data []u8) !fitq.FitqFile {
	tmp := os.join_path(os.temp_dir(), 'es_fitq_ple_${tag}_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp)!
	os.write_file(os.join_path(tmp, 'config.json'), config)!
	os.write_file(os.join_path(tmp, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(tmp, 'tokenizer_config.json'), '{}')!
	os.write_file(os.join_path(tmp, 'fitq_stats.json'), '{"stats":{}}')!
	row_data := hooks_f16_bytes([u16(0x3c00), u16(0x4000), u16(0x4200), u16(0x4400),
		u16(0x4500), u16(0x4600), u16(0x4700), u16(0x4800)])
	mut specs := [
		HooksSpec{
			name:  'ple.ple_embedding.head_offsets'
			dtype: 'I64'
			shape: [i64(offsets.len)]
			data:  hooks_i64_bytes(offsets)
			role:  'ple'
		},
		HooksSpec{
			name:  'ple.ple_embedding.head_vocab_sizes'
			dtype: 'I64'
			shape: [i64(sizes.len)]
			data:  hooks_i64_bytes(sizes)
			role:  'ple'
		},
		HooksSpec{
			name:  'ple.ple_embedding.layer_multipliers'
			dtype: 'I64'
			shape: [i64(lm.len)]
			data:  hooks_i64_bytes(lm)
			role:  'ple'
		},
		HooksSpec{
			name:  'ple.ple_embedding.ngram_embedding.shard_0.weight'
			dtype: 'F16'
			shape: [i64(2), i64(4)]
			data:  row_data
			role:  'ple'
		},
	]
	if extra_shard_shape.len > 0 {
		specs << HooksSpec{
			name:  'ple.ple_embedding.ngram_embedding.shard_1.weight'
			dtype: 'F16'
			shape: extra_shard_shape
			data:  extra_shard_data
			role:  'ple'
		}
	}
	names_json := '{"embedding":"embed.weight","experts":"mlp.experts","head":"head.weight","layers":"layers."}'
	hooks_write_exact_fitq(os.join_path(tmp, 'model.fitq'), names_json, '', specs)!
	f := fitq.fitq_open_folder(tmp)!
	return f
}

fn test_fitq_ple_loader_fails_closed_on_missing_config_and_geometry() {
	cfg := '{"model_type":"qwen4_exp","hidden_size":8,"ple_embed_dim":4,"ngram_size":2,"heads_per_ngram":1}'
	// Missing/invalid config args must fail closed (no hardcoded fallbacks).
	f := hooks_ple_fixture('cfg', cfg, [i64(0), i64(0)], [i64(2), i64(2)], [i64(1), i64(1)],
		[]i64{}, []u8{})!
	defer {
		os.rmdir_all(os.dir(f.path)) or {}
	}
	for args in [[1, 1, 4], [2, 0, 4], [2, 1, 0], [2, 3, 4]] {
		mut pt := ple.new_ple_table('', 0, 16, false)
		mut failed := false
		pt.load_ple_metadata_fitq(&f, args[0], args[1], args[2], 1) or { failed = true }
		assert failed, 'FITQ PLE must fail closed for config args ${args}'
	}
	// Head offset/vocab-size lengths and bounds.
	f2 := hooks_ple_fixture('headlen', cfg, [i64(0)], [i64(2), i64(2)], [i64(1), i64(1)],
		[]i64{}, []u8{})!
	defer {
		os.rmdir_all(os.dir(f2.path)) or {}
	}
	mut pt2 := ple.new_ple_table('', 0, 16, false)
	mut len_failed := false
	pt2.load_ple_metadata_fitq(&f2, 2, 1, 4, 1) or { len_failed = true }
	assert len_failed, 'head_offsets/head_vocab_sizes length mismatch must fail closed'
	f3 := hooks_ple_fixture('headoob', cfg, [i64(1), i64(0)], [i64(2), i64(2)], [i64(1), i64(1)],
		[]i64{}, []u8{})!
	defer {
		os.rmdir_all(os.dir(f3.path)) or {}
	}
	mut pt3 := ple.new_ple_table('', 0, 16, false)
	mut oob_failed := false
	pt3.load_ple_metadata_fitq(&f3, 2, 1, 4, 1) or { oob_failed = true }
	assert oob_failed, 'head offset+vocab exceeding total_rows must fail closed'
	f4 := hooks_ple_fixture('headneg', cfg, [i64(-1), i64(0)], [i64(1), i64(1)], [i64(1), i64(1)],
		[]i64{}, []u8{})!
	defer {
		os.rmdir_all(os.dir(f4.path)) or {}
	}
	mut pt4 := ple.new_ple_table('', 0, 16, false)
	mut neg_failed := false
	pt4.load_ple_metadata_fitq(&f4, 2, 1, 4, 1) or { neg_failed = true }
	assert neg_failed, 'negative head offset must fail closed'
	// Uniform shard geometry: a later shard with different row count/width is
	// refused rather than silently concatenated.
	f5 := hooks_ple_fixture('shardgeo', cfg, [i64(0), i64(0)], [i64(2), i64(2)], [i64(1), i64(1)],
		[i64(1), i64(4)], hooks_f16_bytes([u16(0x3c00), u16(0x4000), u16(0x4200), u16(0x4400)]))!
	defer {
		os.rmdir_all(os.dir(f5.path)) or {}
	}
	mut pt5 := ple.new_ple_table('', 0, 16, false)
	mut geo_failed := false
	pt5.load_ple_metadata_fitq(&f5, 2, 1, 4, 1) or { geo_failed = true }
	assert geo_failed, 'non-uniform PLE shard geometry must fail closed'
	f6 := hooks_ple_fixture('shardwidth', cfg, [i64(0), i64(0)], [i64(2), i64(2)], [i64(1), i64(1)],
		[i64(2), i64(8)], []u8{len: 2 * 8 * 2})!
	defer {
		os.rmdir_all(os.dir(f6.path)) or {}
	}
	mut pt6 := ple.new_ple_table('', 0, 16, false)
	mut width_failed := false
	pt6.load_ple_metadata_fitq(&f6, 2, 1, 4, 1) or { width_failed = true }
	assert width_failed, 'PLE shard row width mismatch must fail closed'
}
