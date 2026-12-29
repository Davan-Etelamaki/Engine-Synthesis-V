// EXLR8 model weight reference-diff and independent golden-vector tests.
// Scope: exlr8_dense_cpu_reference_diff (valid diff, corrupt dense checksum
// negative, no-trellis matrix sentinel) and an independent upstream expected
// vector digest for a decoded dense tensor (not self-consistent decoder parity).
// Targets: V 0.5.3 module model; no CUDA required for this CPU test file.
// Invariants: loader dense decode matches weight_reader reference within bound,
// corrupt input fails closed, and decoded values match upstream golden hashes.
module infra

import crypto.sha256
import cuda
import json2
import loader.exlr8
import loader.fitq
import loader.runtime
import math
import os
import weight_reader

fn ew_test_vectors_dir() string {
	return os.join_path(os.dir(@FILE), '..', '..', '..', 'loader', 'exlr8_vectors')
}

fn ew_test_copy_dir(src string, dst string) ! {
	os.mkdir_all(dst)!
	for entry in os.ls(src)! {
		sp := os.join_path(src, entry)
		dp := os.join_path(dst, entry)
		if os.is_dir(sp) {
			ew_test_copy_dir(sp, dp)!
		} else {
			os.write_file(dp, os.read_file(sp)!)!
		}
	}
}

fn ew_test_write_config(dir string) ! {
	cfg := '{"architectures":["Qwen4ExpForCausalLM"],"model_type":"qwen4_exp","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"rotary_dim":64,"hidden_size":128,"intermediate_size":128,"moe_intermediate_size":128,"shared_expert_intermediate_size":128,"num_experts":2,"num_experts_per_tok":1,"full_attention_interval":1,"linear_num_key_heads":0,"linear_num_value_heads":0,"vocab_size":128,"eos_token_id":127,"max_position_embeddings":128,"original_max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,"hc_count":0,"hc_lowrank":0,"ple_layer_ids":[],"mtp_num_hidden_layers":0,"layer_types":["full_attention"]}'
	os.write_file(os.join_path(dir, 'config.json'), cfg)!
	os.write_file(os.join_path(dir, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(dir, 'tokenizer_config.json'), '{}')!
}

fn ew_test_make_release(tag string, source string, keep_variant string) !string {
	src := os.join_path(ew_test_vectors_dir(), source)
	tmp := os.join_path(os.temp_dir(), 'es_exlr8_weights_${tag}_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp)!
	ew_test_copy_dir(src, tmp)!
	if keep_variant.len > 0 {
		other := if keep_variant == 'golden' { 'allwidths' } else { 'golden' }
		os.rm(os.join_path(tmp, 'manifests', 'exlr8-manifest-${other}.json')) or {}
		os.rm(os.join_path(tmp, 'hashes', 'manifests', 'exlr8-manifest-${other}.json.sha256')) or {}
	}
	ew_test_write_config(tmp)!
	return tmp
}

fn ew_test_jget(m map[string]json2.Any, key string) json2.Any {
	return m[key] or { panic('missing ${key}') }
}

fn ew_test_hex_u32(s string) u32 {
	assert s.len == 8
	mut v := u32(0)
	for i in 0 .. 8 {
		c := s[i]
		d := if c >= `0` && c <= `9` {
			u32(c - `0`)
		} else if c >= `a` && c <= `f` {
			u32(c - `a` + 10)
		} else {
			u32(c - `A` + 10)
		}
		v = (v << 4) | d
	}
	return v
}

fn ew_test_f32_le(vals []f32) []u8 {
	mut out := []u8{cap: vals.len * 4}
	for v in vals {
		b := math.f32_bits(v)
		out << u8(b & 0xff)
		out << u8((b >> 8) & 0xff)
		out << u8((b >> 16) & 0xff)
		out << u8((b >> 24) & 0xff)
	}
	return out
}

fn ew_test_f32_ref(bin []u8, off int, count int) ![]f32 {
	mut out := []f32{len: count}
	for i in 0 .. count {
		o := off + 4 * i
		bits := u32(bin[o]) | (u32(bin[o + 1]) << 8) | (u32(bin[o + 2]) << 16) | (u32(bin[o + 3]) << 24)
		out[i] = math.f32_from_bits(bits)
	}
	return out
}

fn ew_test_ref_diff(vals []f32, ref []f32, label string) (f32, f32) {
	assert vals.len == ref.len, '${label}: length ${vals.len} != ${ref.len}'
	mut max_abs := f32(0)
	mut sum_sq_diff := f64(0)
	mut sum_sq_ref := f64(0)
	for i, v in vals {
		w := ref[i]
		d := math.abs(v - w)
		if math.is_nan(f64(d)) || d > max_abs {
			max_abs = d
		}
		g64 := f64(v)
		w64 := f64(w)
		sum_sq_diff += (g64 - w64) * (g64 - w64)
		sum_sq_ref += w64 * w64
	}
	rel_l2 := if sum_sq_ref > 0 { f32(math.sqrt(sum_sq_diff / sum_sq_ref)) } else { f32(math.sqrt(sum_sq_diff)) }
	return max_abs, rel_l2
}

fn ew_test_diff_rejects(release string) bool {
	m := runtime.load_model_manifest(release) or { return true }
	d := exlr8_dense_cpu_reference_diff(m) or { return true }
	return d < f32(0.0) || d > f32(1e-3)
}

fn test_exlr8_dense_cpu_reference_diff_valid_corrupt_and_empty() ! {
	// Valid release: loader dense trellis decode and weight_reader reference
	// agree numerically, and both match the upstream golden f32 digest.
	tmp := ew_test_make_release('valid', 'valid_release', 'golden')!
	defer {
		os.rmdir_all(tmp) or {}
	}
	manifest := runtime.load_model_manifest(tmp)!
	assert exlr8.exlr8_manifest_is_exlr8(&manifest)
	diff := exlr8_dense_cpu_reference_diff(manifest)!
	assert diff >= f32(0.0), 'reference diff returned sentinel ${diff} on a trellis release'
	assert diff <= f32(1e-4), 'reference diff ${diff} exceeds 1e-4'

	// Independent expected-vector oracle: upstream EXPECTED.json/EXPECTED_F32.bin
	// f32 reference slice for q_proj (golden manifest selects k3 dense layer 0).
	mut session := exlr8.exlr8_decode_session_open(tmp, &manifest)!
	vals := session.decode_f32('model.layers.0.q_proj')!
	assert vals.len == 128 * 128
	// Direct named-trellis reference decode (non-default pmcgx suffix) must
	// agree with the loader decode; this is the path used for dense-000.
	mat0 := session.dense_sel['model.layers.0.q_proj'] or { panic('missing dense selection') }
	cb0 := weight_reader.exlr8_codebook_id(mat0.codebook)!
	bits0 := exlr8_ref_bits_code(mat0.format.width_k4, cb0)!
	layout0 := if mat0.side == 'in' { 1 } else { 0 }
	suh0 := mat0.data['suh']
	store0 := weight_reader.open_safetensors_store(os.join_path(tmp, 'dense', 'exlr8-dense-000.safetensors'))!
	named_ref := weight_reader.dequant_exlr8_matrix_named(store0, suh0[..suh0.len - 4],
		mat0.data['trellis'], bits0, cb0, layout0)!
	assert named_ref.data.len == vals.len
	mut named_max := f32(0)
	for i, v in vals {
		d0 := math.abs(f32(v) - named_ref.data[i])
		if d0 > named_max {
			named_max = d0
		}
	}
	assert named_max <= f32(1e-4), 'named trellis reference diff ${named_max} > 1e-4'
	exp_dir := ew_test_vectors_dir()
	exp_text := os.read_file(os.join_path(exp_dir, 'EXPECTED.json'))!
	exp_root := json2.decode[json2.Any](exp_text)!.as_map()
	dense := ew_test_jget(exp_root, 'dense').as_map()
	entry := ew_test_jget(dense, 'exlr8-dense-000.safetensors').as_map()
	mats := ew_test_jget(entry, 'matrices').as_map()
	q := ew_test_jget(mats, 'q_proj').as_map()
	meta := ew_test_jget(exp_root, 'f32_bin').as_map()
	bin_raw := os.read_file(os.join_path(exp_dir, ew_test_jget(meta, 'file').str()))!
	bin := bin_raw.bytes()
	assert bin.len == int(ew_test_jget(meta, 'bytes').int())
	assert sha256.sum(bin).hex() == ew_test_jget(meta, 'sha256').str()
	ref_meta := ew_test_jget(q, 'f32_ref').as_map()
	ref := ew_test_f32_ref(bin, int(ew_test_jget(ref_meta, 'off').int()),
		int(ew_test_jget(ref_meta, 'count').int()))!
	max_abs, rel_l2 := ew_test_ref_diff(vals, ref, 'q_proj')
	assert max_abs <= f32(1e-5), 'q_proj vs upstream f32_ref max_abs ${max_abs} > 1e-5'
	assert rel_l2 <= f32(1e-5), 'q_proj vs upstream f32_ref rel_l2 ${rel_l2} > 1e-5'

	// Model host hook path (f16 manifest tensor) against the same upstream
	// reference: widened f16 must stay within half-precision rounding error.
	mut ew := Exlr8WeightsState{}
	ew.open_session(&manifest)!
	host_f16 := ew.host_f16_tensor(&manifest, 'model.layers.0.q_proj')!
	direct_f16 := ew.decode_engine_f16(&manifest, 'model.layers.0.q_proj')!
	assert host_f16 == direct_f16
	assert host_f16.len == 128 * 128
	mut host_max_abs := f32(0)
	for i, bits in host_f16 {
		w := f32(fitq.fitq_f16_to_f32(bits))
		d := math.abs(w - ref[i])
		if d > host_max_abs {
			host_max_abs = d
		}
		assert d <= math.abs(ref[i]) * f32(0.002) + f32(0.0005),
			'host f16[${i}] ${w} vs upstream ${ref[i]} (diff ${d})'
	}
	assert host_max_abs <= f32(0.01)
	// Poisoned negative: corrupting one host f16 element (inf) must be caught
	// by the independent oracle check (positive control for sensitivity).
	mut poisoned := host_f16.clone()
	poisoned[7] = u16(0x7c00)
	mut poison_detected := false
	for i, bits in poisoned {
		w := f32(fitq.fitq_f16_to_f32(bits))
		d := math.abs(w - ref[i])
		if math.is_nan(f64(d)) || math.is_inf(f64(d), 0)
			|| d > math.abs(ref[i]) * f32(0.002) + f32(0.0005) {
			poison_detected = true
			break
		}
	}
	assert poison_detected, 'poisoned f16 element must fail the oracle tolerance'
	// Engine manifest bytes are the little-endian f16 encoding of host_f16.
	engine_bytes := ew.decode_engine_manifest_tensor(&manifest, 'model.layers.0.q_proj')!
	assert engine_bytes.len == host_f16.len * 2
	for i, bits in host_f16 {
		assert engine_bytes[i * 2] == u8(bits & 0xff)
		assert engine_bytes[i * 2 + 1] == u8((bits >> 8) & 0xff)
	}

	// Negative case: corrupt the dense tensor payload (checksum mismatch).
	bad := ew_test_make_release('corrupt', 'valid_release', 'golden')!
	defer {
		os.rmdir_all(bad) or {}
	}
	legacy_path := os.join_path(bad, 'dense', 'exlr8-extra-legacy.safetensors')
	raw := os.read_file(legacy_path)!.bytes()
	assert raw.len > 64
	mut tampered := raw.clone()
	tampered[tampered.len / 2] = tampered[tampered.len / 2] ^ u8(0xff)
	os.write_file(legacy_path, tampered.bytestr())!
	assert ew_test_diff_rejects(bad), 'corrupt dense payload must fail closed in reference diff'

	// Regression: corrupt dense-000 (the sorted-later dense file, holding the
	// q_proj trellis matrix) while leaving extra-legacy intact. Every trellis
	// matrix must be checked, so this must fail closed as well.
	bad0 := ew_test_make_release('corrupt0', 'valid_release', 'golden')!
	defer {
		os.rmdir_all(bad0) or {}
	}
	dense_path := os.join_path(bad0, 'dense', 'exlr8-dense-000.safetensors')
	raw0 := os.read_file(dense_path)!.bytes()
	assert raw0.len > 64
	mut hlen := u64(0)
	for bi in 0 .. 8 {
		hlen |= u64(raw0[bi]) << u64(bi * 8)
	}
	hdr0 := json2.decode[json2.Any](raw0[8..8 + int(hlen)].bytestr())!.as_map()
	qent := ew_test_jget(hdr0, 'q_proj.k3.trellis.pmcgx').as_map()
	qoffs := ew_test_jget(qent, 'data_offsets').as_array()
	qstart := 8 + int(hlen) + int(qoffs[0].int())
	qend := 8 + int(hlen) + int(qoffs[1].int())
	assert qend > qstart + 32
	mut tampered0 := raw0.clone()
	tampered0[qstart + 16] = tampered0[qstart + 16] ^ u8(0xff)
	os.write_file(dense_path, tampered0.bytestr())!
	assert ew_test_diff_rejects(bad0), 'corrupt dense-000 q_proj trellis payload must fail closed in reference diff'

	// Negative case: a release whose only dense file holds non-trellis
	// matrices (no trellis source) returns the -1.0 sentinel.
	empty := ew_test_make_release('nodense', 'valid_release', 'golden')!
	defer {
		os.rmdir_all(empty) or {}
	}
	os.rm(os.join_path(empty, 'dense', 'exlr8-dense-000.safetensors')) or {}
	os.rm(os.join_path(empty, 'dense', 'exlr8-extra-legacy.safetensors')) or {}
	empty_manifest := runtime.load_model_manifest(empty)!
	empty_diff := exlr8_dense_cpu_reference_diff(empty_manifest)!
	assert empty_diff == f32(-1.0), 'no-trellis release diff ${empty_diff} != -1.0'

	// stage_engine_bytes fails closed on missing tensor name.
	mut es := Exlr8WeightsState{}
	mut sl := runtime.ShardLoader{
		dry_run: true
	}
	if _ := es.stage_engine_bytes(&empty_manifest, cuda.StreamPair{}, mut sl, 'no_such_tensor', []u8{}) {
		assert false, 'missing tensor must fail closed in stage_engine_bytes'
	}
}
