// Scope: Per-layer EXL3 diffusion checkpoint manifest parsing and SHA256 verification.
// Targets: list and dict quantization.json layouts, missing-file rejection, digest mismatch detection.
// Invariants: path traversal is rejected and tampered shard bytes never pass SHA256 verification.
module diffusion

import crypto.sha256
import encoding.hex
import os

fn make_temp_manifest_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_diff_manifest_${tag}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	return dir
}

fn test_parse_and_verify_exl3_manifest_list_layout() {
	dir := make_temp_manifest_dir('list')
	defer {
		os.rmdir_all(dir) or {}
	}
	layer_bytes := 'fake-layer-shard-0'.bytes()
	ret_bytes := 'fake-retained-norm'.bytes()
	layer_sha := hex.encode(sha256.sum(layer_bytes))
	ret_sha := hex.encode(sha256.sum(ret_bytes))
	os.write_file_array(os.join_path(dir, 'layer_0.safetensors'), layer_bytes) or { panic(err) }
	os.write_file_array(os.join_path(dir, 'retained.safetensors'), ret_bytes) or { panic(err) }
	os.write_file(os.join_path(dir, 'config.json'), '{}') or { panic(err) }
	manifest_json := '{
		"format": "exl3",
		"bits": 4,
		"effective_bpw": 4.12,
		"layers": [
			{"name": "blocks.0.attn.qkv", "file": "layer_0.safetensors", "sha256": "${layer_sha}", "bits": 4, "in_features": 3072, "out_features": 9216}
		],
		"retained": [
			{"name": "norm.weight", "file": "retained.safetensors", "sha256": "${ret_sha}", "dtype": "BF16"}
		]
	}'
	os.write_file(os.join_path(dir, 'quantization.json'), manifest_json) or { panic(err) }

	m := parse_exl3_diffusion_manifest(dir) or { panic(err) }
	assert m.format == 'exl3'
	assert m.bits == 4
	assert m.effective_bpw > 4.1 && m.effective_bpw < 4.2
	assert m.layers.len == 1
	assert m.layers[0].name == 'blocks.0.attn.qkv'
	assert m.layers[0].in_features == 3072
	assert m.layers[0].out_features == 9216
	assert m.retained.len == 1
	assert m.retained[0].dtype == 'BF16'
	assert m.config_path == os.join_path(dir, 'config.json')

	count_no_hash := verify_exl3_manifest_files(&m, false) or { panic(err) }
	assert count_no_hash == 2
	count_hash := verify_exl3_manifest_files(&m, true) or { panic(err) }
	assert count_hash == 2
}

fn test_parse_and_verify_exl3_manifest_dict_layout() {
	dir := make_temp_manifest_dir('dict')
	defer {
		os.rmdir_all(dir) or {}
	}
	shard_bytes := 'dict-layer-bytes'.bytes()
	shard_sha := hex.encode(sha256.sum(shard_bytes))
	os.write_file_array(os.join_path(dir, 'b0.safetensors'), shard_bytes) or { panic(err) }
	manifest_json := '{
		"quant_method": "exl3",
		"bits": 3,
		"layers": {
			"blocks.0.ffn.out": {"file": "b0.safetensors", "sha256": "${shard_sha}", "shape": [2048, 8192]}
		},
		"retained_tensors": {
			"t_emb.bias": {"file": "b0.safetensors", "sha256": "${shard_sha}", "dtype": "F32"}
		}
	}'
	os.write_file(os.join_path(dir, 'quantization.json'), manifest_json) or { panic(err) }

	m := parse_exl3_diffusion_manifest(dir) or { panic(err) }
	assert m.layers.len == 1
	assert m.layers[0].name == 'blocks.0.ffn.out'
	assert m.layers[0].bits == 3
	assert m.layers[0].out_features == 2048
	assert m.layers[0].in_features == 8192
	assert m.retained.len == 1
	assert m.retained[0].name == 't_emb.bias'
	checked := verify_exl3_manifest_files(&m, true) or { panic(err) }
	assert checked == 2
}

fn test_exl3_manifest_tampered_missing_and_traversal_fail() {
	dir := make_temp_manifest_dir('fail')
	defer {
		os.rmdir_all(dir) or {}
	}
	orig_bytes := 'good-weights-0123'.bytes()
	orig_sha := hex.encode(sha256.sum(orig_bytes))
	os.write_file_array(os.join_path(dir, 'w.safetensors'), 'bad!-weights-0123'.bytes()) or {
		panic(err)
	}
	tamper_json := '{
		"layers": [{"name": "l0", "file": "w.safetensors", "sha256": "${orig_sha}"}]
	}'
	os.write_file(os.join_path(dir, 'quantization.json'), tamper_json) or { panic(err) }
	m_tamper := parse_exl3_diffusion_manifest(dir) or { panic(err) }
	mut tamper_failed := false
	verify_exl3_manifest_files(&m_tamper, true) or { tamper_failed = true }
	assert tamper_failed

	missing_json := '{
		"layers": [{"name": "l0", "file": "does_not_exist.safetensors", "sha256": "${orig_sha}"}]
	}'
	os.write_file(os.join_path(dir, 'quantization.json'), missing_json) or { panic(err) }
	m_missing := parse_exl3_diffusion_manifest(dir) or { panic(err) }
	mut missing_failed := false
	verify_exl3_manifest_files(&m_missing, false) or { missing_failed = true }
	assert missing_failed

	traversal_json := '{
		"layers": [{"name": "l0", "file": "../secret.safetensors", "sha256": "${orig_sha}"}]
	}'
	os.write_file(os.join_path(dir, 'quantization.json'), traversal_json) or { panic(err) }
	mut traversal_failed := false
	parse_exl3_diffusion_manifest(dir) or { traversal_failed = true }
	assert traversal_failed
}

fn test_parse_and_verify_real_schema_5bit_manifest() {
	dir := make_temp_manifest_dir('real_5bit')
	defer {
		os.rmdir_all(dir) or {}
	}
	layer_bytes := 'layer-suh-svh-trellis'.bytes()
	unq_bytes := 'retained-73-bf16-tensors'.bytes()
	tc_bytes := '{"in_channels":64,"num_layers":30}'.bytes()
	layer_sha := hex.encode(sha256.sum(layer_bytes))
	unq_sha := hex.encode(sha256.sum(unq_bytes))
	tc_sha := hex.encode(sha256.sum(tc_bytes))
	os.write_file_array(os.join_path(dir, 'layers/l0.safetensors'), layer_bytes) or {
		os.mkdir_all(os.join_path(dir, 'layers')) or { panic(err) }
		os.write_file_array(os.join_path(dir, 'layers/l0.safetensors'), layer_bytes) or {
			panic(err)
		}
	}
	os.write_file_array(os.join_path(dir, 'unquantized.safetensors'), unq_bytes) or { panic(err) }
	os.write_file_array(os.join_path(dir, 'transformer_config.json'), tc_bytes) or { panic(err) }
	manifest_json := '{
		"schema_version": 1,
		"source": {"repo_id": "example/model-5bit", "revision": "abc123"},
		"bits": 5,
		"calibration": [],
		"transformer_config_sha256": "${tc_sha}",
		"complete": true,
		"unquantized_sha256": "${unq_sha}",
		"unquantized_state_bytes": 1024,
		"quantized_state_bytes": 2048,
		"effective_bits_per_source_element": 5.08,
		"layers": {
			"transformer_blocks.0.attn.to_q": {
				"name": "transformer_blocks.0.attn.to_q",
				"file": "layers/l0.safetensors",
				"sha256": "${layer_sha}",
				"evaluated_sha256": "${layer_sha}",
				"mcg": true,
				"mul1": false,
				"bias": true,
				"bits": 5,
				"in_features": 3072,
				"out_features": 3072,
				"calibration_rows": 128,
				"proxy_error": 0.0012,
				"source_weight_bytes": 18874368,
				"quantized_state_bytes": 11796480
			}
		}
	}'
	os.write_file(os.join_path(dir, 'quantization.json'), manifest_json) or { panic(err) }

	m := parse_exl3_diffusion_manifest(dir) or { panic(err) }
	assert m.schema_version == 1
	assert m.bits == 5
	assert m.complete
	assert m.effective_bpw > 5.07 && m.effective_bpw < 5.09
	assert m.unquantized_file == 'unquantized.safetensors'
	assert m.unquantized_sha256 == unq_sha
	assert m.transformer_config_sha256 == tc_sha
	assert m.config_path == os.join_path(dir, 'transformer_config.json')
	assert m.unquantized_state_bytes == 1024
	assert m.quantized_state_bytes == 2048
	assert m.layers.len == 1
	assert m.layers[0].mcg
	assert !m.layers[0].mul1
	assert m.layers[0].bias
	assert m.layers[0].calibration_rows == 128
	assert m.layers[0].evaluated_sha256 == layer_sha

	// Verifies layer shard + unquantized.safetensors + transformer_config.json = 3 files
	checked := verify_exl3_manifest_files(&m, true) or { panic(err) }
	assert checked == 3

	// Tampered unquantized.safetensors must fail SHA256 verification
	os.write_file_array(os.join_path(dir, 'unquantized.safetensors'), 'corrupted-unq'.bytes()) or {
		panic(err)
	}
	mut unq_failed := false
	verify_exl3_manifest_files(&m, true) or { unq_failed = true }
	assert unq_failed

	// Restore unquantized.safetensors, tamper transformer_config.json -> must fail
	os.write_file_array(os.join_path(dir, 'unquantized.safetensors'), unq_bytes) or { panic(err) }
	os.write_file_array(os.join_path(dir, 'transformer_config.json'), '{}'.bytes()) or { panic(err) }
	mut tc_failed := false
	verify_exl3_manifest_files(&m, true) or { tc_failed = true }
	assert tc_failed
}
