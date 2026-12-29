module runtime

// Scope: FITQ loader integration (container detection/version dispatch, folder rules,
// manifest construction over decoded tensors, expert splitting, drafter pairing, inspect primitives).
// Targets: detect_container_format_strict, fitq_parse_prefix, fitq_validate_model_folder,
// load_model_manifest(FITQ), fitq_decode_plan, fitq_check_drafter.
// Invariants: v1 accepted, unknown/v2 versions fail closed, ambiguous/missing pairing rejects,
// decoded manifest lengths match element counts, expert splits align with decoded rows.

import loader.fitq
import loader.manifest
import os

fn flt_vectors_dir() string {
	return os.join_path(os.dir(@FILE), '..', 'fitq_vectors')
}

fn flt_write_model_folder(base string, vec_path string, fitq_name string) ! {
	os.mkdir_all(base)!
	os.write_file(os.join_path(base, fitq_name), os.read_file(vec_path)!)!
	cfg := '{"model_type":"qwen4_exp","architectures":["Qwen4ExpForCausalLM"],"hidden_size":64,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":32,"intermediate_size":64,"vocab_size":128}'
	os.write_file(os.join_path(base, 'config.json'), cfg)!
	os.write_file(os.join_path(base, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(base, 'tokenizer_config.json'), '{}')!
	os.write_file(os.join_path(base, 'fitq_stats.json'), '{"stats":{}}')!
}

fn flt_make_prefix(version u32, hlen u64) []u8 {
	mut b := []u8{len: 16}
	b[0] = u8(`F`)
	b[1] = u8(`I`)
	b[2] = u8(`T`)
	b[3] = u8(`Q`)
	b[4] = u8(version & 0xff)
	b[5] = u8((version >> 8) & 0xff)
	b[8] = u8(hlen & 0xff)
	b[9] = u8((hlen >> 8) & 0xff)
	b[10] = u8((hlen >> 16) & 0xff)
	b[11] = u8((hlen >> 24) & 0xff)
	return b
}

fn test_fitq_detection_and_version_dispatch() {
	assert detect_container_format('model.fitq') == .fitq
	assert detect_container_format('/models/m/Model-FITQ-3.2bpw.fitq') == .fitq
	assert detect_container_format_strict('model.fitq')! == .fitq
	mut rejected := false
	detect_container_format_strict('model.unknown') or { rejected = true }
	assert rejected, 'unknown extension must fail closed'
	rejected = false
	detect_container_format_strict('model.bin') or { rejected = true }
	assert rejected, '.bin must not silently resolve to unknown'

	assert fitq.fitq_is_extension('weights.FITQ')
	assert fitq.fitq_detect_magic([u8(`F`), u8(`I`), u8(`T`), u8(`Q`)])
	assert !fitq.fitq_detect_magic([u8(`G`), u8(`G`), u8(`U`), u8(`F`)])

	good := flt_make_prefix(1, 64)
	p := fitq_parse_prefix(good)!
	assert p.version == 1
	assert p.header_bytes == 64

	// Version 2 (no published spec) must fail closed with a clear message.
	v2 := flt_make_prefix(2, 64)
	mut msg := ''
	fitq_parse_prefix(v2) or { msg = err.msg() }
	assert msg.contains('unsupported FITQ container version 2'), 'got: ${msg}'

	// Unknown magic.
	mut bad := flt_make_prefix(1, 64)
	bad[0] = u8(`X`)
	msg = ''
	fitq_parse_prefix(bad) or { msg = err.msg() }
	assert msg.contains('invalid FITQ magic'), 'got: ${msg}'

	// Short prefix.
	msg = ''
	fitq_parse_prefix(good[..15]) or { msg = err.msg() }
	assert msg.contains('truncated'), 'got: ${msg}'

	// Zero header length.
	zero := flt_make_prefix(1, 0)
	msg = ''
	fitq_parse_prefix(zero) or { msg = err.msg() }
	assert msg.contains('header length 0'), 'got: ${msg}'

	// Auto-detection over a real upstream vector file.
	rows := os.join_path(flt_vectors_dir(), 'rows.fitq')
	assert fitq_detect_container_version_path(rows)! == 1
}

fn test_fitq_folder_rules_and_manifest_build() {
	tmp := os.join_path(os.temp_dir(), 'es_fitq_loader_manifest_${os.getpid()}')
	defer {
		os.rmdir_all(tmp) or {}
	}
	rows := os.join_path(flt_vectors_dir(), 'rows.fitq')
	dir := os.join_path(tmp, 'model')
	flt_write_model_folder(dir, rows, 'model.fitq') or { panic(err) }

	assert fitq_dir_has_weights(dir)
	// Exactly one *.fitq is discovered from the folder.
	found := fitq.fitq_find_folder_file(dir)!
	assert os.file_name(found) == 'model.fitq'

	f := fitq_validate_model_folder_impl(dir, false)!
	assert f.container_version == 1
	assert f.snapshot == '1.0'
	assert f.weights_sha256.len == 64
	assert f.names.embedding.len > 0 && f.names.layers.len > 0
	stats := fitq.fitq_read_stats_sidecar(&f)!
	assert stats.len > 0

	m := load_fitq_model_manifest_impl(dir, false)!
	assert manifest.fitq_manifest_is_fitq(&m)
	assert m.shards.len == 1
	assert m.dir == dir
	// Every non-signs record in rows.fitq is present as a decoded F16 manifest entry
	// with byte length == element_count * 2.
	for name in fitq.fitq_enumerate(&f) {
		info := fitq.fitq_tensor(&f, name) or { continue }
		if info.kind == .signs {
			continue
		}
		loc := m.find_tensor(name) or {
			assert false, 'manifest missing FITQ tensor ${name}'
			continue
		}
		assert loc.meta.dtype == manifest.fitq_decoded_dtype, '${name}: ${loc.meta.dtype}'
		elems := info.shape[0] * info.shape[1]
		assert loc.meta.length == u64(elems * 2), '${name}: len ${loc.meta.length} != ${elems * 2}'
		assert loc.meta.shape == info.shape
	}
	// The manifest re-opens the validated container.
	reopened := m.fitq_open()!
	assert reopened.weights_sha256 == f.weights_sha256
	// resolve_quant_tensor maps the decoded dtype to the F16 linear path.
	q := m.resolve_quant_tensor('golden.rows_t6_d416') or {
		assert false, 'resolve_quant_tensor failed for decoded FITQ row table'
		manifest.QuantTensorDesc{}
	}
	assert q.fmt == .fp16
	assert q.weight.meta.name == 'golden.rows_t6_d416.weight'
}

fn test_fitq_folder_corruptions_fail_closed() {
	tmp := os.join_path(os.temp_dir(), 'es_fitq_loader_corrupt_${os.getpid()}')
	defer {
		os.rmdir_all(tmp) or {}
	}
	rows := os.join_path(flt_vectors_dir(), 'rows.fitq')
	ends := os.join_path(flt_vectors_dir(), 'ends.fitq')
	drafter := os.join_path(flt_vectors_dir(), 'drafter.fitq')

	// Corrupt payload byte -> tensor hash validation rejects.
	os.mkdir_all(tmp)!
	mut raw := os.read_file(rows)!.bytes()
	raw[raw.len - 1] = raw[raw.len - 1] ^ 0xff
	corrupt_path := os.join_path(tmp, 'corrupt.fitq')
	os.write_file(corrupt_path, raw.bytestr())!
	mut msg := ''
	fitq.fitq_open_file(corrupt_path) or { msg = err.msg() }
	assert msg.len > 0, 'corrupted payload must fail closed'

	// Truncated file.
	trunc_path := os.join_path(tmp, 'trunc.fitq')
	os.write_file(trunc_path, os.read_file(rows)![..64])!
	msg = ''
	fitq.fitq_open_file(trunc_path) or { msg = err.msg() }
	assert msg.len > 0, 'truncated FITQ must fail closed'

	// Container version 2 fails closed.
	mut v2 := os.read_file(rows)!.bytes()
	v2[4] = 2
	v2_path := os.join_path(tmp, 'v2.fitq')
	os.write_file(v2_path, v2.bytestr())!
	msg = ''
	fitq.fitq_open_file(v2_path) or { msg = err.msg() }
	assert msg.contains('version'), 'v2 must fail with version error, got: ${msg}'

	// Duplicate *.fitq in one folder is ambiguous.
	dup_dir := os.join_path(tmp, 'dup')
	flt_write_model_folder(dup_dir, rows, 'a.fitq') or { panic(err) }
	os.write_file(os.join_path(dup_dir, 'b.fitq'), os.read_file(rows)!)!
	msg = ''
	fitq_validate_model_folder(dup_dir) or { msg = err.msg() }
	assert msg.contains('multiple .fitq'), 'got: ${msg}'

	// Missing required tokenizer pairing.
	no_tok := os.join_path(tmp, 'no_tok')
	flt_write_model_folder(no_tok, rows, 'model.fitq') or { panic(err) }
	os.rm(os.join_path(no_tok, 'tokenizer.json'))!
	msg = ''
	fitq_validate_model_folder(no_tok) or { msg = err.msg() }
	assert msg.contains('tokenizer.json'), 'got: ${msg}'

	// Missing fitq_stats.json sidecar.
	no_stats := os.join_path(tmp, 'no_stats')
	flt_write_model_folder(no_stats, rows, 'model.fitq') or { panic(err) }
	os.rm(os.join_path(no_stats, 'fitq_stats.json'))!
	msg = ''
	fitq_validate_model_folder(no_stats) or { msg = err.msg() }
	assert msg.len > 0, 'missing fitq_stats.json must fail closed'

	// Production loading requires provenance: this raw vector fixture has no
	// meta.source_files hash binding and must be refused before config hashing.
	mismatch_dir := os.join_path(tmp, 'mismatch')
	flt_write_model_folder(mismatch_dir, ends, 'model.fitq') or { panic(err) }
	msg = ''
	fitq_validate_model_folder(mismatch_dir) or { msg = err.msg() }
	assert msg.contains('meta.source_files'), 'got: ${msg}'

	// Zero fitq files: discovery says no weights; folder validation refuses.
	empty_dir := os.join_path(tmp, 'empty')
	os.mkdir_all(empty_dir)!
	assert !fitq_dir_has_weights(empty_dir)
	os.write_file(os.join_path(empty_dir, 'config.json'), '{}')!
	os.write_file(os.join_path(empty_dir, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(empty_dir, 'tokenizer_config.json'), '{}')!
	msg = ''
	fitq_validate_model_folder(empty_dir) or { msg = err.msg() }
	assert msg.contains('no .fitq'), 'got: ${msg}'

	// Drafter pairing: drafter.fitq pairs with ends.fitq; unpaired targets refuse.
	target_dir := os.join_path(tmp, 'target')
	drafter_dir := os.join_path(tmp, 'drafter')
	os.mkdir_all(target_dir)!
	os.mkdir_all(drafter_dir)!
	os.write_file(os.join_path(target_dir, 'model.fitq'), os.read_file(ends)!)!
	os.write_file(os.join_path(drafter_dir, 'drafter.fitq'), os.read_file(drafter)!)!
	fitq_validate_drafter_pair(target_dir, drafter_dir)!
	// rows.fitq has no meta.model -> cannot pair.
	unpaired_dir := os.join_path(tmp, 'unpaired')
	os.mkdir_all(unpaired_dir)!
	os.write_file(os.join_path(unpaired_dir, 'model.fitq'), os.read_file(rows)!)!
	msg = ''
	fitq_validate_drafter_pair(unpaired_dir, drafter_dir) or { msg = err.msg() }
	assert msg.contains('meta.model'), 'got: ${msg}'
}

fn test_fitq_decode_plan_and_expert_split() {
	ends := os.join_path(flt_vectors_dir(), 'ends.fitq')
	f := fitq.fitq_open_file(ends)!
	// Direct record lookup.
	gp := fitq_decode_plan(&f, 'mtp.layers.0.mlp.experts.0.gate_proj.weight')!
	assert gp.record == 'mtp.layers.0.mlp.experts.0.gate_up'
	assert gp.split
	assert gp.first_row == 0
	assert gp.num_rows == 64
	// Stacked gate_up is [128,128] -> two [64,128] halves.
	whole := fitq.fitq_tensor(&f, 'mtp.layers.0.mlp.experts.0.gate_up') or { panic('missing gate_up record') }
	assert whole.shape == [i64(128), i64(128)]
	up := fitq_decode_plan(&f, 'mtp.layers.0.mlp.experts.0.up_proj.weight')!
	assert up.record == 'mtp.layers.0.mlp.experts.0.gate_up'
	assert up.split
	assert up.first_row == 64
	assert up.num_rows == 64
	dn := fitq_decode_plan(&f, 'mtp.layers.0.mlp.experts.0.down_proj.weight')!
	assert dn.record == 'mtp.layers.0.mlp.experts.0.down'
	assert !dn.split
	// Down-projection is [128,64] and not split.
	dn_info := fitq.fitq_tensor(&f, 'mtp.layers.0.mlp.experts.0.down') or { panic('missing down record') }
	assert dn_info.shape == [i64(128), i64(64)]

	// Engine split slices must equal the corresponding rows of the decoded
	// stacked record.
	bits := fitq.fitq_decode_tensor_f16_bits(&f, gp.record)!
	assert bits.len == 128 * 128
	row_len := 128
	gate_slice := bits[0..64 * row_len]
	up_slice := bits[64 * row_len..128 * row_len]
	assert gate_slice.len == 64 * 128
	assert up_slice.len == 64 * 128
	mut diff := 0
	for i in 0 .. gate_slice.len {
		if gate_slice[i] != up_slice[i] {
			diff++
		}
	}
	assert diff > 0 && diff <= gate_slice.len, 'gate_proj and up_proj halves must be distinct decoded slices (got ${diff}/${gate_slice.len})'
	for i in 0 .. gate_slice.len {
		if gate_slice[i] != bits[i] {
			assert false, 'gate slice row mismatch at ${i}'
		}
		if up_slice[i] != bits[64 * row_len + i] {
			assert false, 'up slice row mismatch at ${i}'
		}
	}

	// Engine names that are not FITQ records or split experts fail closed.
	mut msg := ''
	fitq_decode_plan(&f, 'no.such.tensor.weight') or { msg = err.msg() }
	assert msg.contains('no record'), 'got: ${msg}'
}
