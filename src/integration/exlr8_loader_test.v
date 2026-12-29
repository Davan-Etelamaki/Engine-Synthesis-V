// EXLR8 release/loader integration tests: manifest selection, dense and
// expert decode coverage, hash/index verification, and fail-closed negative
// fixtures.
module integration

import json2
import loader.exlr8
import loader.manifest
import loader.runtime
import os

fn exlr8_t_root() string {
	return os.join_path(os.dir(@FILE), '..', 'loader', 'exlr8_vectors')
}

fn exlr8_t_jget(j json2.Any, key string) json2.Any {
	return j.as_map()[key] or { panic('missing ${key}') }
}

fn exlr8_t_copy_link(src string, dst string) ! {
	if os.is_dir(src) {
		os.mkdir_all(dst)!
		for e in os.ls(src)! {
			exlr8_t_copy_link(os.join_path(src, e), os.join_path(dst, e))!
		}
	} else {
		raw := os.read_file(src)!
		os.write_file(dst, raw)!
	}
}

fn exlr8_t_stage_release(tag string) !string {
	base := os.join_path(os.temp_dir(), 'exlr8_loader_${tag}_${os.getpid()}')
	os.mkdir_all(base)!
	for d in ['dense', 'experts', 'manifests', 'hashes'] {
		exlr8_t_copy_link(os.join_path(exlr8_t_root(), 'valid_release', d), os.join_path(base, d))!
	}
	cfg := '{"model_type":"qwen4_exp","architectures":["Qwen4ExpForCausalLM"],"hidden_size":128,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"intermediate_size":128,"vocab_size":128}'
	os.write_file(os.join_path(base, 'config.json'), cfg)!
	return base
}

fn test_exlr8_loader_release_discovery_hashes() {
	root_dir := exlr8_t_root()
	valid := os.join_path(root_dir, 'valid_release')
	mixed := os.join_path(root_dir, 'mixed_release')
	assert exlr8.exlr8_dir_is_release(valid)
	assert exlr8.exlr8_dir_is_release(mixed)
	rel := exlr8.exlr8_release_discover(valid)!
	assert rel.dense_files.len == 3
	assert rel.expert_index_files.len >= 1
	assert rel.manifest_json.len == 2
	// EXPECTED file keys carry the release prefix; verify each against its release root.
	exp := json2.decode[json2.Any](os.read_file(os.join_path(root_dir, 'EXPECTED.json'))!)!
	files := exp.as_map()['files'] or { panic('no files') }.as_map()
	mut n := 0
	for key, _ in files {
		k := key.str()
		mut root := ''
		mut relpath := ''
		if k.starts_with('valid_release/') {
			root = valid
			relpath = k['valid_release/'.len..]
		} else if k.starts_with('mixed_release/') {
			root = mixed
			relpath = k['mixed_release/'.len..]
		} else {
			continue
		}
		if relpath.contains('hashes/') {
			continue
		}
		sidecar := exlr8.exlr8_release_hash_sidecar(relpath)
		if !os.is_file(os.join_path(root, sidecar)) {
			continue
		}
		exlr8.exlr8_release_verify_hash(root, relpath)!
		n++
	}
	assert n > 0
	// Tampered hash sidecar is rejected.
	mut bad := false
	exlr8.exlr8_release_hash_parse('not-a-hash\n', 'bad') or { bad = true }
	assert bad
	bad_text := os.read_file(os.join_path(root_dir, 'negative', 'bad_hash.sha256'))!
	line := exlr8.exlr8_release_hash_parse(bad_text, 'bad')!
	assert line.sha256 == '0'.repeat(64)
	assert line.bytes == u64(123)
}

fn test_exlr8_loader_manifest_and_decode_session() {
	root := exlr8_t_stage_release('decode')!
	defer {
		os.rmdir_all(root) or {}
	}
	// Manifest parse + requires validation.
	m := exlr8.exlr8_manifest_load(root, 'golden')!
	assert m.format == exlr8.exlr8_manifest_v4_format
	assert m.layers.len == 1
	exlr8.exlr8_manifest_validate_requires(m)!
	plan := exlr8.exlr8_manifest_layer(&m, 0) or { panic('layer 0') }
	assert plan.gate.len == 2
	assert plan.gate[0][0] == 'k0p5'
	assert plan.gate[1][0] == 'k1p25'
	assert plan.down[0] == 'mxfp4'
	assert plan.down[1] == 'k5p5'
	assert plan.shared_gate[0] == 'k6'
	assert plan.shared_down == 'fp8b32'
	// Unknown requires fail closed when the requires gate runs (also for
	// safetensors manifests via exlr8_manifest_load_safetensors).
	mut bad_req := exlr8.exlr8_manifest_load(root, 'golden')!
	bad_req.requires = exlr8.Exlr8Requires{
		trellis: bad_req.requires.trellis
		stores:  bad_req.requires.stores
		mixing:  'bogus'
	}
	mut req_bad := false
	exlr8.exlr8_manifest_validate_requires(&bad_req) or { req_bad = true }
	assert req_bad, 'unknown requires.mixing must fail requires validation'
	// Model manifest builds decoded entries and routes through EXLR8.
	mm := exlr8.exlr8_build_model_manifest(root, 'golden')!
	assert exlr8.exlr8_manifest_is_exlr8(&mm)
	assert mm.tensor_index.len > 0
	mut has_f16 := false
	mut has_f32 := false
	for _, loc in mm.tensor_index {
		if loc.meta.dtype == manifest.exlr8_decoded_f16 { has_f16 = true }
		if loc.meta.dtype == manifest.exlr8_decoded_f32 { has_f32 = true }
	}
	assert has_f16
	assert has_f32, 'EXLR8 manifest must expose f32 decoded vectors (vocab norm)'
	// Multiple manifest variants fail closed when no name is chosen.
	mut amb_load := false
	runtime.load_model_manifest(root) or { amb_load = true }
	assert amb_load
	// With a single manifest variant, load_model_manifest auto-detects EXLR8.
	os.rm(os.join_path(root, 'manifests', 'exlr8-manifest-allwidths.json'))!
	lm := runtime.load_model_manifest(root)!
	assert exlr8.exlr8_manifest_is_exlr8(&lm)
	// decode_raw_quant_format accepts decoded dtypes.
	assert manifest.resolve_raw_quant_format(manifest.exlr8_decoded_f16, 'x')? == .fp16
	assert manifest.resolve_raw_quant_format(manifest.exlr8_decoded_f32, 'x')? == .fp32
	// Session open named variant and decode a dense vector + matrix + expert.
	mut s := exlr8.exlr8_decode_session_open_named(root, &mm, 'golden')!
	mut decoded_any := false
	for name, loc in mm.tensor_index {
		if name in s.expert_map {
			continue
		}
		if loc.meta.dtype == manifest.exlr8_decoded_f16 && !decoded_any {
			bits := s.decode_f16_bits(name)!
			assert bits.len * 2 == int(loc.meta.length)
			decoded_any = true
			break
		}
	}
	assert decoded_any
	// Decode every dense entry (invariants: length matches manifest).
	for name, loc in mm.tensor_index {
		if name in s.expert_map { continue }
		if loc.meta.dtype == manifest.exlr8_decoded_f16 {
			bits := s.decode_f16_bits(name)!
			assert bits.len * 2 == int(loc.meta.length), '${name} len'
		} else {
			vals := s.decode_f32(name)!
			assert vals.len * 4 == int(loc.meta.length), '${name} f32 len'
		}
	}
	// Decode every routed/shared expert projection: shapes must match manifest,
	// and any synthetic native unit containing overflowing/NaN bytes fails closed.
	mut decoded_experts := 0
	mut rejected_nonfinite := 0
	for name, loc in mm.tensor_index {
		if name !in s.expert_map { continue }
		if vals := s.decode_f32(name) {
			assert vals.len * 2 == int(loc.meta.length), '${name} expert len'
			assert loc.meta.shape.len == 2
			assert i64(vals.len) == loc.meta.shape[0] * loc.meta.shape[1]
			decoded_experts++
		} else {
			assert err.msg().contains('non-finite') || err.msg().contains('NaN'),
				'unexpected expert decode error for ${name}: ${err}'
			rejected_nonfinite++
		}
	}
	assert decoded_experts >= 7, 'expected finite experts to decode, got ${decoded_experts}'
	assert rejected_nonfinite >= 1, 'expected non-finite synthetic native expert to fail closed'
	// Index validation: a tampered stored checksum fails closed when verified.
	neg := os.join_path(exlr8_t_root(), 'negative', 'bad_expert_checksum_index.safetensors')
	bad_idx := exlr8.exlr8_expert_index_load(neg)!
	bad_b := bad_idx.blocks['k4p5'] or { panic('bad index missing k4p5') }
	off, ulen := exlr8.exlr8_expert_block_entry(&bad_b, 0, 0, 0)!
	wbytes := os.read_file(os.join_path(exlr8_t_root(), 'valid_release', 'experts',
		'exlr8-layer-000.k4p5.safetensors'))!.bytes()
	mut bad_ck := false
	exlr8.exlr8_expert_checksum_verify(wbytes[int(off)..int(off + ulen)],
		bad_b.gate_svh[0..128], bad_b.gate_su_block[0..1], []u8{},
		exlr8.exlr8_expert_block_checksum(&bad_b, 0, 0, 0)!) or { bad_ck = true }
	assert bad_ck
	// Unnamed open works now that the release has one manifest variant.
	mut s2 := exlr8.exlr8_decode_session_open(root, &lm)!
	assert s2.manifest_name == 'golden'
}

fn test_exlr8_loader_invalid_manifests_fail_closed() {
	neg := os.join_path(exlr8_t_root(), 'negative')
	for f in ['manifest_malformed.json', 'manifest_bad_version.json', 'manifest_missing_requires.json', 'manifest_bad_requires_width.json', 'manifest_bad_requires_store.json', 'manifest_bad_requires_mixing.json', 'manifest_bad_dense_width.json', 'manifest_bad_layer_width.json'] {
		text := os.read_file(os.join_path(neg, f))!
		mut failed := false
		m := exlr8.exlr8_manifest_parse_json(text, f) or {
			failed = true
			exlr8.Exlr8Manifest{}
		}
		if !failed {
			exlr8.exlr8_manifest_validate_requires(&m) or { failed = true }
		}
		if !failed && f == 'manifest_bad_dense_width.json' {
			// Bad dense pick is caught against the dense file.
			dw := exlr8.exlr8_manifest_dense_widths(&m, 0)
			df := exlr8.exlr8_dense_file_load(os.join_path(exlr8_t_root(), 'valid_release', 'dense',
				'exlr8-dense-000.safetensors'))!
			exlr8.exlr8_dense_select(&df, dw) or { failed = true }
		}
		assert failed, 'negative manifest ${f} was accepted'
	}
}
