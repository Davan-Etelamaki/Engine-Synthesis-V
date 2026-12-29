module qwen4

// Scope: EXLR8 model-path hooks (manifest -> decode session -> arena staging,
// host-side f16/f32 decode, drafter tensor bytes, fail-closed negatives).
// Targets: exlr8_open_session, exlr8_preload_weights, exlr8_decode_engine_f16,
// exlr8_decode_engine_f32, exlr8_stage_engine_bytes, exlr8_host_f16_tensor,
// exlr8_host_f32_tensor, dflash_drafter_exlr8_tensor_bytes.
// Invariants: every manifest tensor is materialized once at manifest precision
// and bound in ShardLoader.device_ptrs; ambiguous/corrupt releases fail closed.

import config
import crypto.sha256
import loader.exlr8
import loader.fitq
import loader.manifest as loader_manifest
import loader.runtime
import model.dflash
import model.qwen4.runtime as q4rt
import os

fn exlr8_test_copy_dir(src string, dst string) ! {
	os.mkdir_all(dst)!
	for entry in os.ls(src)! {
		sp := os.join_path(src, entry)
		dp := os.join_path(dst, entry)
		if os.is_dir(sp) {
			exlr8_test_copy_dir(sp, dp)!
		} else {
			os.write_file(dp, os.read_file(sp)!)!
		}
	}
}

fn exlr8_test_write_config(dir string, hidden int, vocab int) ! {
	cfg := '{"architectures":["Qwen4ExpForCausalLM"],"model_type":"qwen4_exp","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"rotary_dim":64,"hidden_size":${hidden},"intermediate_size":128,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"num_experts":2,"num_experts_per_tok":1,"full_attention_interval":1,"linear_num_key_heads":0,"linear_num_value_heads":0,"vocab_size":${vocab},"eos_token_id":127,"max_position_embeddings":128,"original_max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,"hc_count":0,"hc_lowrank":0,"ple_layer_ids":[],"mtp_num_hidden_layers":0,"layer_types":["full_attention"]}'
	os.write_file(os.join_path(dir, 'config.json'), cfg)!
	os.write_file(os.join_path(dir, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(dir, 'tokenizer_config.json'), '{}')!
}

// exlr8_test_make_release copies the upstream-generated golden release fixture
// into a temp directory, optionally keeps only the golden manifest variant, and
// writes a minimal model config so ModelManifest construction can consume it.
fn exlr8_test_make_release(tag string, variant string) !string {
	src := os.join_path(os.dir(@FILE), '..', '..', 'loader', 'exlr8_vectors')
	tmp := os.join_path(os.temp_dir(), 'es_exlr8_model_${tag}_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp)!
	exlr8_test_copy_dir(os.join_path(src, 'valid_release'), tmp)!
	if variant.len > 0 {
		other := if variant == 'golden' { 'allwidths' } else { 'golden' }
		os.rm(os.join_path(tmp, 'manifests', 'exlr8-manifest-${other}.json')) or {}
		os.rm(os.join_path(tmp, 'hashes', 'manifests', 'exlr8-manifest-${other}.json.sha256')) or {}
	}
	exlr8_test_write_config(tmp, 128, 128)!
	return tmp
}

fn test_exlr8_model_manifest_preload_and_host_decode() {
	tmp := exlr8_test_make_release('good', 'allwidths') or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	manifest := runtime.load_model_manifest(tmp) or { panic(err) }
	assert exlr8.exlr8_manifest_is_exlr8(&manifest)
	assert manifest.cfg.hidden_size == 128
	// Dense layer matrix, dense vectors, vocab vectors, routed and shared experts.
	for name in ['model.embed_tokens', 'lm_head', 'model.norm.weight',
		'model.layers.0.q_proj', 'model.layers.0.o_proj',
		'model.layers.0.mlp.experts.0.gate_proj.weight',
		'model.layers.0.mlp.experts.1.down_proj.weight',
		'model.layers.0.mlp.shared_experts.gate_proj.weight',
		'model.layers.0.mlp.shared_experts.down_proj.weight'] {
		if _ := manifest.find_tensor(name) {
		} else {
			panic('EXLR8 manifest missing tensor ${name}')
		}
	}
	mut m := Qwen4ExpModel{
		manifest: manifest
	}
	m.exlr8_weights.open_session(&m.manifest) or { panic(err) }
	assert m.exlr8_weights.active
	// Dry-run preload stages every manifest tensor once and binds device_ptrs.
	mut sl := runtime.new_shard_loader(manifest, &m.device_arena, true)
	decoded := m.exlr8_weights.preload_weights(&m.manifest, m.streams, mut sl) or { panic(err) }
	assert decoded > 0
	assert sl.loaded_count == decoded
	mut expect_bytes := u64(0)
	mut expect_cursor := u64(0)
	mut non_empty := 0
	for _, loc in manifest.tensor_index {
		if loc.meta.length == 0 {
			continue
		}
		non_empty++
		expect_bytes += loc.meta.length
		expect_cursor += (loc.meta.length + 255) & ~u64(255)
		if _ := sl.device_ptrs[loc.meta.name] {
		} else {
			panic('EXLR8 arena pointer missing ${loc.meta.name}')
		}
	}
	assert decoded == non_empty
	assert sl.loaded_bytes == expect_bytes
	assert sl.weight_cursor == expect_cursor
	// Host f16/f32 helpers agree with the staged decode of the same tensor.
	f16 := m.exlr8_weights.host_f16_tensor(&m.manifest, 'model.layers.0.q_proj') or { panic(err) }
	f16_direct := m.exlr8_weights.decode_engine_f16(&m.manifest, 'model.layers.0.q_proj') or { panic(err) }
	assert f16.len == f16_direct.len
	assert f16 == f16_direct
	assert f16.len == 128 * 128
	f32_vals := m.exlr8_weights.host_f32_tensor(&m.manifest, 'model.layers.0.q_proj') or { panic(err) }
	assert f32_vals.len == f16.len
	for i in 0 .. 16 {
		assert f32_vals[i] == fitq.fitq_f16_to_f32(f16[i]),
			'EXLR8 host f32[${i}] ${f32_vals[i]} != f16-widened ${fitq.fitq_f16_to_f32(f16[i])}'
	}
	// F32-manifest vector (norm.weight) decodes through the f32 manifest dtype.
	norm_loc := manifest.find_tensor('model.norm.weight') or { panic('missing model.norm.weight') }
	assert norm_loc.meta.dtype == loader_manifest.exlr8_decoded_f32
	norm_f32 := m.exlr8_weights.decode_engine_f32(&m.manifest, 'model.norm.weight') or { panic(err) }
	assert norm_f32.len == 128
	raw_norm := m.exlr8_weights.decode_engine_manifest_tensor(&m.manifest, 'model.norm.weight') or { panic(err) }
	assert raw_norm.len == 128 * 4
	// Expert tensor decodes to [inter, hidden] f16 bytes in manifest shape.
	raw_gate := m.exlr8_weights.decode_engine_manifest_tensor(&m.manifest, 'model.layers.0.mlp.experts.0.gate_proj.weight') or {
		panic(err)
	}
	gate_loc := manifest.find_tensor('model.layers.0.mlp.experts.0.gate_proj.weight') or { panic('missing gate_proj') }
	assert u64(raw_gate.len) == gate_loc.meta.length
	assert raw_gate.len == 128 * 128 * 2
	for name in ['model.layers.0.q_proj', 'model.layers.0.mlp.experts.0.gate_proj.weight'] {
		data := m.exlr8_weights.decode_engine_manifest_tensor(&m.manifest, name) or { panic(err) }
		loc := manifest.find_tensor(name) or { panic('missing ${name}') }
		assert u64(data.len) == loc.meta.length
	}
}

fn test_exlr8_fail_closed_ambiguous_and_corrupt() {
	// Two manifest variants without an explicit selection must fail closed.
	tmp := exlr8_test_make_release('ambiguous', '') or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	mut ambiguous_failed := false
	if _ := runtime.load_model_manifest(tmp) {
	} else {
		ambiguous_failed = true
	}
	assert ambiguous_failed, 'EXLR8 multiple manifest variants must fail closed'

	// Corrupt dense checksum must fail at decode/staging, never stage wrong data.
	bad_tmp := exlr8_test_make_release('badsum', 'golden') or { panic(err) }
	defer {
		os.rmdir_all(bad_tmp) or {}
	}
	neg := os.join_path(os.dir(@FILE), '..', '..', 'loader', 'exlr8_vectors', 'negative',
		'bad_dense_checksum.safetensors')
	bad_dense := os.join_path(bad_tmp, 'dense', 'exlr8-dense-000.safetensors')
	bad_raw := os.read_file(neg)!
	os.write_file(bad_dense, bad_raw) or { panic(err) }
	// Keep the release hash sidecar consistent so the decoded-base checksum
	// (not the transport hash) is what rejects the corrupt dense payload.
	bad_side := os.join_path(bad_tmp, 'hashes', 'dense', 'exlr8-dense-000.safetensors.sha256')
	os.write_file(bad_side, '${sha256.sum(bad_raw.bytes()).hex()} ${bad_raw.len}\n') or { panic(err) }
	manifest := runtime.load_model_manifest(bad_tmp) or { panic(err) }
	cfg := config.RuntimeConfig{
		page_size:              16
		max_batch_size:         1
		contexts:               1
		max_seq_len:            64
		graph_buckets:          []
		gr_coop_enabled:        false
		lm_head_screen_enabled: false
		draft_lm_32k_enabled:   false
	}
	mut m := build_qwen4_exp(cfg, manifest, 4.0) or { panic(err) }
	mut corrupt_failed := false
	if _ := m.load_weights(true) {
	} else {
		corrupt_failed = true
	}
	assert corrupt_failed, 'EXLR8 corrupt dense checksum must fail closed during production load'
	// Tampered transport hash (without updating the sidecar) fails at the
	// production open path inside load_weights as well.
	other_tmp := exlr8_test_make_release('badhash', 'golden') or { panic(err) }
	defer {
		os.rmdir_all(other_tmp) or {}
	}
	tamper_path := os.join_path(other_tmp, 'experts', 'exlr8-layer-000.k0p5.safetensors')
	mut tampered := os.read_file(tamper_path)!.bytes()
	tampered << u8(0)
	os.write_file(tamper_path, tampered.bytestr()) or { panic(err) }
	other_manifest := runtime.load_model_manifest(other_tmp) or { panic(err) }
	mut om := build_qwen4_exp(cfg, other_manifest, 4.0) or { panic(err) }
	mut hash_failed := false
	if _ := om.load_weights(true) {
	} else {
		hash_failed = true
	}
	assert hash_failed, 'tampered expert file must fail closed at production model load'

	// A non-EXLR8 manifest must not open an EXLR8 session.
	mut plain := Qwen4ExpModel{}
	mut non_exlr8_failed := false
	if _ := plain.exlr8_weights.open_session(&plain.manifest) {
	} else {
		non_exlr8_failed = true
	}
	assert non_exlr8_failed, 'EXLR8 session must refuse a non-EXLR8 manifest'
}

fn test_exlr8_drafter_pair_and_tensor_bytes() {
	target := exlr8_test_make_release('pair_t', 'allwidths') or { panic(err) }
	defer {
		os.rmdir_all(target) or {}
	}
	drafter := exlr8_test_make_release('pair_d', 'allwidths') or { panic(err) }
	defer {
		os.rmdir_all(drafter) or {}
	}
	exlr8.exlr8_validate_drafter_pair(target, drafter) or { panic(err) }
	// Mismatched hidden_size must fail the pair gate.
	exlr8_test_write_config(drafter, 256, 128) or { panic(err) }
	mut mismatch_failed := false
	if _ := exlr8.exlr8_validate_drafter_pair(target, drafter) {
	} else {
		mismatch_failed = true
	}
	assert mismatch_failed, 'EXLR8 drafter pair must reject mismatched hidden_size'
	exlr8_test_write_config(drafter, 128, 128) or { panic(err) }
	// Drafter tensor decode bytes match the model's manifest tensor decode.
	for name in ['model.embed_tokens', 'model.layers.0.q_proj',
		'model.layers.0.mlp.experts.0.up_proj.weight'] {
		manifest := runtime.load_model_manifest(drafter) or { panic(err) }
		mut sess := exlr8.exlr8_decode_session_open(drafter, &manifest) or { panic(err) }
		loc := manifest.find_tensor(name) or { panic('missing ${name}') }
		raw := dflash.dflash_drafter_exlr8_tensor_bytes(mut sess, name, loc) or { panic(err) }
		mut m := Qwen4ExpModel{
			manifest: manifest
		}
		m.exlr8_weights.open_session(&m.manifest) or { panic(err) }
		want := m.exlr8_weights.decode_engine_manifest_tensor(&m.manifest, name) or { panic(err) }
		assert raw == want
		assert u64(raw.len) == loc.meta.length
	}
	// Non-EXLR8 manifest cannot be paired as an EXLR8 drafter.
	mut plain_target_failed := false
	if _ := exlr8.exlr8_validate_drafter_pair('/tmp/no-such-exlr8-target', drafter) {
	} else {
		plain_target_failed = true
	}
	assert plain_target_failed
}

// Public model load path: build_qwen4_exp + Qwen4ExpModel.load_weights opens
// the EXLR8 decode session and stages decoded weights through the production
// dispatch path (no manual Qwen4ExpModel{manifest} construction).
fn test_exlr8_public_model_load_path() {
	tmp := exlr8_test_make_release('public', 'allwidths') or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	manifest := runtime.load_model_manifest(tmp) or { panic(err) }
	cfg := config.RuntimeConfig{
		page_size:              16
		max_batch_size:         1
		contexts:               1
		max_seq_len:            64
		graph_buckets:          []
		gr_coop_enabled:        false
		lm_head_screen_enabled: false
		draft_lm_32k_enabled:   false
	}
	mut m := build_qwen4_exp(cfg, manifest, 4.0) or { panic(err) }
	loaded := m.load_weights(true) or { panic(err) }
	assert loaded > 0
	assert m.exlr8_weights.active
	assert m.exlr8_weights.session.expert_map.len > 0
	// A non-EXLR8 manifest must not open an EXLR8 session through the public
	// load path (no manual state injection).
	mut plain_a := &q4rt.Qwen4Arenas{}
	mut plain := Qwen4ExpModel{
		manifest:      loader_manifest.ModelManifest{}
		arenas:        plain_a
		weight_loader: &q4rt.Qwen4WeightLoader{
			arenas: plain_a
		}
	}
	plain.weight_loader.exlr8 = plain.exlr8_weights
	_ := plain.load_weights(true) or { 0 }
	assert !plain.exlr8_weights.active, 'public load_weights must not activate EXLR8 for a non-EXLR8 manifest'
}
