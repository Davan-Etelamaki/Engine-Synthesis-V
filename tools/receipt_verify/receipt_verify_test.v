// Scope: Positive and sabotage unit tests for provenance-bound receipt
// verification, bounded pre-parse JSON validation (caps/UTF-8/surrogates/bidi/
// dup keys), canonical/volatile-free SHA256 vectors, and markdown table checks.
module main

import crypto.sha256
import os

const valid_sha_a = '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
const valid_sha_b = 'fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210'

fn test_receipt_verify_positive_and_sabotage() {
	good_rev := '{"phase":"post-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":true,"e2e_receipt_sha256":"${valid_sha_b}","artifact_sha256":"${valid_sha_b}"}'
	good_ver := '{"source_tree_sha256":"${valid_sha_a}","status":"GREEN","artifact_sha256":"${valid_sha_b}"}'
	r_pos := verify_review_receipt_json_for_phase(good_rev, valid_sha_a, 'post-swap')
	assert r_pos.ok, 'good_rev failed: ${r_pos.errors}'
	assert verify_verify_receipt_json(good_ver, valid_sha_a).ok

	// Sabotage: stale SHA, non-zero findings, false gpu test, malformed JSON, bad status.
	assert !verify_review_receipt_json_for_phase(good_rev, valid_sha_b, 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"source_tree_sha256":"${valid_sha_a}","findings_count":1,"cuda_gpu_test_pass":true}', '', 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":false}', '', 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"source_tree_sha256":"${valid_sha_a}","findings_count":false,"cuda_gpu_test_pass":true}', '', 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"source_tree_sha256":"${valid_sha_a}","findings_count":"0","cuda_gpu_test_pass":true}', '', 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"source_tree_sha256":"${valid_sha_a}","findings_count":null,"cuda_gpu_test_pass":true}', '', 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":"true"}', '', 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"artifact_sha256":""}', '', 'post-swap').ok
	assert !verify_verify_receipt_json('{"source_tree_sha256":"${valid_sha_a}","status":"GREEN","artifact_sha256":""}', '').ok
	assert !verify_review_receipt_json_for_phase('{bad json', '', 'post-swap').ok
	assert !verify_verify_receipt_json('{"source_tree_sha256":"${valid_sha_a}","status":"RED"}', '').ok

	// Legacy "verdict" compatibility alongside "status": agree/single pass; disagree/invalid/missing fail.
	assert verify_verify_receipt_json('{"source_tree_sha256":"${valid_sha_a}","verdict":"PASS"}', valid_sha_a).ok
	assert verify_verify_receipt_json('{"source_tree_sha256":"${valid_sha_a}","verdict":"GREEN"}', valid_sha_a).ok
	assert verify_verify_receipt_json('{"source_tree_sha256":"${valid_sha_a}","status":"PASS","verdict":"PASS"}', valid_sha_a).ok
	assert !verify_verify_receipt_json('{"source_tree_sha256":"${valid_sha_a}","status":"PASS","verdict":"GREEN"}', valid_sha_a).ok
	assert !verify_verify_receipt_json('{"source_tree_sha256":"${valid_sha_a}","status":"PASS","verdict":"RED"}', valid_sha_a).ok
	assert !verify_verify_receipt_json('{"source_tree_sha256":"${valid_sha_a}","verdict":"RED"}', valid_sha_a).ok
	assert !verify_verify_receipt_json('{"source_tree_sha256":"${valid_sha_a}","verdict":123}', valid_sha_a).ok
	assert !verify_verify_receipt_json('{"source_tree_sha256":"${valid_sha_a}"}', valid_sha_a).ok

	// Pair verification + mismatch + missing file.
	dir := os.join_path(os.temp_dir(), 'es_rv_test_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { assert false }
	defer {
		os.rmdir_all(dir) or {}
	}
	rp := os.join_path(dir, 'rev.json')
	vp := os.join_path(dir, 'ver.json')
	assert !verify_receipt_pair_for_phase(rp, vp, '', 'post-swap').ok
	os.write_file(rp, good_rev) or { assert false }
	os.write_file(vp, good_ver) or { assert false }
	assert verify_receipt_pair_for_phase(rp, vp, valid_sha_a, 'post-swap').ok

	mismatch_ver := '{"source_tree_sha256":"${valid_sha_b}","status":"PASS"}'
	os.write_file(vp, mismatch_ver) or { assert false }
	assert !verify_receipt_pair_for_phase(rp, vp, '', 'post-swap').ok

	// Phase validation: pre-swap and post-swap parity with review_receipt_gate.sh.
	pre_rev := '{"phase":"pre-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":false}'
	legacy_post_rev := '{"source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":true,"e2e_receipt_sha256":"${valid_sha_b}"}'
	assert verify_review_receipt_json_for_phase(pre_rev, valid_sha_a, 'pre-swap').ok
	assert verify_review_receipt_json_for_phase(good_rev, valid_sha_a, 'pre-swap').ok
	assert verify_review_receipt_json_for_phase(legacy_post_rev, valid_sha_a, 'post-swap').ok
	assert !verify_review_receipt_json_for_phase(pre_rev, valid_sha_a, 'post-swap').ok
	assert !verify_review_receipt_json_for_phase(pre_rev, valid_sha_a, 'bogus').ok
	assert !verify_review_receipt_json_for_phase(good_rev, valid_sha_a, '').ok
	assert !verify_review_receipt_json_for_phase('{"phase":"pre-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":true}', valid_sha_a, 'pre-swap').ok
	assert !verify_review_receipt_json_for_phase('{"phase":"pre-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":false,"e2e_receipt_sha256":"${valid_sha_b}"}', valid_sha_a, 'pre-swap').ok
	assert !verify_review_receipt_json_for_phase('{"phase":"pre-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true}', valid_sha_a, 'pre-swap').ok
	assert !verify_review_receipt_json_for_phase('{"phase":"post-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":false,"e2e_receipt_sha256":"${valid_sha_b}"}', valid_sha_a, 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"phase":"post-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"e2e_receipt_sha256":"${valid_sha_b}"}', valid_sha_a, 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"phase":"post-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":true}', valid_sha_a, 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"phase":"post-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":true,"e2e_receipt_sha256":"bad"}', valid_sha_a, 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"phase":"post-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":true,"e2e_receipt_sha256":123}', valid_sha_a, 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"phase":"post-swap","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":"true","e2e_receipt_sha256":"${valid_sha_b}"}', valid_sha_a, 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"phase":null,"source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":true,"e2e_receipt_sha256":"${valid_sha_b}"}', valid_sha_a, 'post-swap').ok
	assert !verify_review_receipt_json_for_phase('{"phase":"bogus","source_tree_sha256":"${valid_sha_a}","findings_count":0,"cuda_gpu_test_pass":true,"live_behavioral_pass":true,"e2e_receipt_sha256":"${valid_sha_b}"}', valid_sha_a, 'post-swap').ok
	os.write_file(vp, good_ver) or { assert false }
	os.write_file(rp, pre_rev) or { assert false }
	assert verify_receipt_pair_for_phase(rp, vp, valid_sha_a, 'pre-swap').ok
	assert !verify_receipt_pair_for_phase(rp, vp, valid_sha_a, 'post-swap').ok
	assert !verify_receipt_pair_for_phase(rp, vp, valid_sha_a, 'invalid').ok
}

fn test_strict_preparse_caps_utf8_surrogates_bidi_and_dup_keys() {
	// Byte size cap.
	oversize := '"' + 'a'.repeat(max_receipt_bytes + 1) + '"'
	if _ := validate_receipt_json_strict(oversize) {
		assert false, 'oversized payload must fail'
	}
	// Nesting depth cap: 64 passes, 65 fails.
	d64 := '['.repeat(64) + ']'.repeat(64)
	_ = validate_receipt_json_strict(d64) or {
		assert false, 'depth 64 must pass: ${err}'
		return
	}
	d65 := '['.repeat(65) + ']'.repeat(65)
	if _ := validate_receipt_json_strict(d65) {
		assert false, 'depth 65 must fail'
	}
	// Array item cap: 1000 passes, 1001 fails.
	mut items_1000 := []string{len: 1000, init: '0'}
	_ = validate_receipt_json_strict('[' + items_1000.join(',') + ']') or {
		assert false, '1000 array items must pass: ${err}'
		return
	}
	items_1000 << '0'
	if _ := validate_receipt_json_strict('[' + items_1000.join(',') + ']') {
		assert false, '1001 array items must fail'
	}
	// Object field cap: 1000 passes, 1001 fails.
	mut fields := []string{cap: 1001}
	for i := 0; i < 1000; i++ {
		fields << '"k${i}":0'
	}
	_ = validate_receipt_json_strict('{' + fields.join(',') + '}') or {
		assert false, '1000 object fields must pass: ${err}'
		return
	}
	fields << '"k1000":0'
	if _ := validate_receipt_json_strict('{' + fields.join(',') + '}') {
		assert false, '1001 object fields must fail'
	}
	// Invalid UTF-8 sequences (invalid lead, overlong, truncated, raw UTF-8 surrogate).
	for bad_bytes in [
		[u8(`"`), 0xff, 0xfe, `"`],
		[u8(`"`), 0xc0, 0xaf, `"`],
		[u8(`"`), 0xe2, 0x82, `"`],
		[u8(`"`), 0xed, 0xa0, 0x80, `"`],
	] {
		if _ := validate_receipt_json_strict(bad_bytes.bytestr()) {
			assert false, 'invalid UTF-8 bytes must fail'
		}
	}
	// Surrogates: lone high/low fail, valid pair passes.
	if _ := validate_receipt_json_strict('"\\uD800"') {
		assert false, 'lone high surrogate must fail'
	}
	if _ := validate_receipt_json_strict('"\\uDC00"') {
		assert false, 'lone low surrogate must fail'
	}
	_ = validate_receipt_json_strict('"\\uD83D\\uDE00"') or {
		assert false, 'valid surrogate pair must pass: ${err}'
		return
	}
	// Control and bidi escapes + raw UTF-8 RLO (U+202E = E2 80 AE).
	for bad in ['"\\u0007"', '"\\u001b"', '"\\u007f"', '"\\u0085"', '"\\u202e"', '"\\u2066"', '"\\u061c"',
		'"\\u200f"'] {
		if _ := validate_receipt_json_strict(bad) {
			assert false, 'control/bidi escape ${bad} must fail'
		}
	}
	raw_rlo := [u8(`"`), 0xe2, 0x80, 0xae, `"`].bytestr()
	if _ := validate_receipt_json_strict(raw_rlo) {
		assert false, 'raw UTF-8 RLO bidi char must fail'
	}
	// Duplicate keys: literal, unicode-escaped, canonical -0 vs 0.
	for dup in ['{"a":1,"a":2}', '{"a":1,"\\u0061":2}', '{"0":1,"-0":2}'] {
		if _ := validate_receipt_json_strict(dup) {
			assert false, 'duplicate key payload ${dup} must fail'
		}
	}
}

fn test_canonical_json_conformance_and_volatile_free_sidecar_hash() {
	v1 := '{"b":[-0,2.0],"a":1}'
	v2 := '{\n  "a" : 1 ,\n  "b" : [ 0 , 2 ]\n}'
	c1 := canonical_json_encode(v1, false) or {
		assert false, 'canonicalize v1 failed: ${err}'
		return
	}
	assert c1 == '{"a":1,"b":[0,2]}', 'unexpected canonical form: ${c1}'
	expected := sha256.hexhash('{"a":1,"b":[0,2]}')
	h1 := canonical_json_sha256(v1) or {
		assert false, '${err}'
		return
	}
	h2 := canonical_json_sha256(v2) or {
		assert false, '${err}'
		return
	}
	assert h1 == expected
	assert h2 == expected

	// Volatile-free sidecar hash ignores id/ts/timestamp/run_id recursively.
	s1 := '{"id":"run-1","ts":100,"a":1,"nested":{"run_id":"r1","timestamp":"2026-01-01","v":2}}'
	s2 := '{"id":"run-2","ts":999,"a":1,"nested":{"run_id":"r2","timestamp":"2026-12-31","v":2}}'
	s3 := '{"id":"run-2","ts":999,"a":1,"nested":{"run_id":"r2","timestamp":"2026-12-31","v":3}}'
	sh1 := volatile_free_sidecar_sha256(s1) or {
		assert false, '${err}'
		return
	}
	sh2 := volatile_free_sidecar_sha256(s2) or {
		assert false, '${err}'
		return
	}
	sh3 := volatile_free_sidecar_sha256(s3) or {
		assert false, '${err}'
		return
	}
	assert sh1 == sh2, 'volatile-free hash must ignore id/ts/run_id/timestamp'
	assert sh1 != sh3, 'volatile-free hash must change on payload change'
}

fn test_verify_markdown_tables_positive_and_sabotage() {
	good_md := [
		'# Scorecard',
		'| Stage | Before (ms) | After (ms) | Delta (ms) |',
		'| --- | ---: | ---: | ---: |',
		'| A | 10 ms | 8 ms | -2 ms |',
		'| B | 20 ms | 12 ms | -8 ms |',
		'| Total | 30 ms | 20 ms | -10 ms |',
	].join('\n')
	assert verify_markdown_tables(good_md).ok

	good_avg := [
		'| Metric | Latency (ms) |',
		'| --- | ---: |',
		'| r1 | 10.0 |',
		'| r2 | 20.0 |',
		'| Avg | 15.0 |',
	].join('\n')
	assert verify_markdown_tables(good_avg).ok

	// Sabotage: column mismatch, unit mismatch, wrong total, wrong avg, wrong delta, empty md.
	bad_cols := '| A | B |\n| --- | --- |\n| 1 |\n'
	assert !verify_markdown_tables(bad_cols).ok
	bad_unit := '| A | Latency (ms) |\n| --- | ---: |\n| r1 | 10 ms |\n| r2 | 2 s |\n'
	assert !verify_markdown_tables(bad_unit).ok
	bad_total := '| A | Count |\n| --- | ---: |\n| r1 | 10 |\n| r2 | 20 |\n| Total | 31 |\n'
	assert !verify_markdown_tables(bad_total).ok
	bad_avg := '| A | Latency (ms) |\n| --- | ---: |\n| r1 | 10.0 |\n| r2 | 20.0 |\n| Avg | 18.0 |\n'
	assert !verify_markdown_tables(bad_avg).ok
	bad_delta := '| S | Before | After | Delta |\n| --- | ---: | ---: | ---: |\n| r1 | 10 | 8 | -3 |\n'
	assert !verify_markdown_tables(bad_delta).ok
	assert !verify_markdown_tables('# no tables here\n').ok
}
