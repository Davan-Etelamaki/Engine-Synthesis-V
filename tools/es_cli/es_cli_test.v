// Scope: Unit tests for relocated standalone CLI/bench/oracle/packaging/spec-dist helpers.
// Targets: build_abba_schedule, evaluate_mrig_ab, compare_semver, verify_signed_update,
//          evaluate_spec_dist_gate, tvd_distance, jsd_divergence, verify_api_contract.
// Invariants: ABBA symmetry, strict semver total order, fail-closed signature check, and exact TVD/JSD bounds.
module es_cli

import crypto.hmac
import crypto.sha256
import os

fn test_bench_harness_abba_and_refusal() {
	sched := build_abba_schedule(4)
	assert sched.len == 4
	assert sched[0] == 'A' && sched[1] == 'B' && sched[2] == 'B' && sched[3] == 'A'
	assert is_refusal_response('I cannot assist with that request.')
	assert !is_refusal_response('The capital of France is Paris.')
	line := format_ledger_line(LedgerEntry{
		run_id:  'run-1'
		commit:  'abc1234'
		regime:  'decode'
		metric:  'decode_tps'
		value:   120.5
		passed:  true
		ts_unix: 1700000000
	})
	assert line.contains('"commit":"abc1234"')
	assert line.contains('"metric":"decode_tps"')
	assert line.contains('"value":120.5000')
}

fn test_packaging_semver_and_signed_update() {
	assert (compare_semver('0.1.0', '0.1.1') or { panic(err) }) < 0
	assert (compare_semver('1.2.3', '1.2.3') or { panic(err) }) == 0
	assert (compare_semver('2.0.0', '1.9.9') or { panic(err) }) > 0
	payload := 'engine-synthesis-release-payload'.bytes()
	key := 'test-signing-key-32-bytes-minimum!'
	digest := sha256.hexhash(payload.bytestr())
	sig := hmac.new(key.bytes(), '0.2.0|${digest}'.bytes(), sha256.sum, sha256.block_size).hex()
	ok := verify_signed_update(UpdateManifest{
		version:         '0.2.0'
		current_version: '0.1.0'
		sha256_hex:      digest
		signature_hex:   sig
	}, payload, key) or { false }
	assert ok
	bad := verify_signed_update(UpdateManifest{
		version:         '0.0.9'
		current_version: '0.1.0'
		sha256_hex:      digest
		signature_hex:   sig
	}, payload, key) or { false }
	assert !bad
	bad_ver_sig := verify_signed_update(UpdateManifest{
		version:         '0.3.0'
		current_version: '0.1.0'
		sha256_hex:      digest
		signature_hex:   sig
	}, payload, key) or { false }
	assert !bad_ver_sig
}

fn test_spec_dist_gate_and_oracle_contract() {
	same := evaluate_spec_dist_gate([u64(50), 50], [u64(50), 50], 0.025, 3.5)
	assert same.passed
	assert tvd_distance([0.5, 0.5], [0.5, 0.5]) == 0.0
	assert jsd_divergence([0.5, 0.5], [0.5, 0.5]) == 0.0
	div := evaluate_spec_dist_gate([u64(90), 10], [u64(10), 90], 0.025, 3.5)
	assert !div.passed
	empty := evaluate_spec_dist_gate([u64(0), 0], [u64(0), 0], 0.025, 3.5)
	assert !empty.passed
	spec := ContractSchemaSpec{
		route:          '/v1/chat/completions'
		expected_code:  200
		required_keys:  ['id', 'choices']
		forbidden_keys: ['secret']
	}
	ok_api := verify_api_contract(spec, 200, '{"id":"x","choices":[]}')
	assert ok_api.passed && ok_api.status_ok && ok_api.missing.len == 0 && ok_api.leaked.len == 0
	bad_api := verify_api_contract(spec, 200, '{"id":"x"}')
	assert !bad_api.passed && bad_api.missing == ['choices']
	leak_api := verify_api_contract(spec, 200, '{"id":"x","choices":[],"secret":"k"}')
	assert !leak_api.passed && leak_api.leaked == ['secret']
	status_api := verify_api_contract(spec, 500, '{"id":"x","choices":[]}')
	assert !status_api.passed && !status_api.status_ok
}

fn test_run_cli_oracle_check_non_circular_and_detects_mismatch() {
	rep_self, ok_self := run_cli_oracle_check([])
	assert ok_self, 'expected self_oracle pass, got ${rep_self}'
	assert rep_self.contains('"mode":"self_oracle"')
	assert rep_self.contains('"logit_neg_ok":true')
	assert rep_self.contains('"tmpl_ok":true')
	assert rep_self.contains('"contract_ok":true')
	assert rep_self.contains('"spec_dist_ok":true')
	assert rep_self.contains('"regrade_ok":true')
	assert rep_self.contains('"ui_manifest_ok":true')

	_, ok_one := run_cli_oracle_check(['only_one.json'])
	assert !ok_one

	tmp_dir := os.join_path(os.temp_dir(), 'es_cli_oracle_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	lhs_path := os.join_path(tmp_dir, 'lhs.json')
	rhs_ok_path := os.join_path(tmp_dir, 'rhs_ok.json')
	rhs_bad_path := os.join_path(tmp_dir, 'rhs_bad.json')
	empty_path := os.join_path(tmp_dir, 'empty.json')
	os.write_file(lhs_path, '[2.0, 1.0, 0.0]') or { panic(err) }
	os.write_file(rhs_ok_path, '[2.0002, 1.0001, -0.0001]') or { panic(err) }
	os.write_file(rhs_bad_path, '[1.0, 2.5, 0.0]') or { panic(err) }
	os.write_file(empty_path, '   \n') or { panic(err) }

	rep_pair_ok, ok_pair := run_cli_oracle_check([lhs_path, rhs_ok_path])
	assert ok_pair, 'expected close file pair pass, got ${rep_pair_ok}'
	assert rep_pair_ok.contains('"mode":"file_pair"')

	rep_pair_bad, ok_bad := run_cli_oracle_check([lhs_path, rhs_bad_path])
	assert !ok_bad, 'expected mismatched file pair fail, got ${rep_pair_bad}'
	assert rep_pair_bad.contains('"logit_ok":false')

	rep_empty, ok_empty := run_cli_oracle_check([empty_path, rhs_ok_path])
	assert !ok_empty, 'expected empty vector file fail, got ${rep_empty}'
	assert rep_empty.contains('"invalid_lhs_json"')

	_, ok_three := run_cli_oracle_check([lhs_path, rhs_ok_path, empty_path])
	assert !ok_three

	nonnum_path := os.join_path(tmp_dir, 'nonnum.json')
	bool_path := os.join_path(tmp_dir, 'bool.json')
	os.write_file(nonnum_path, '["not_a_number", null]') or { panic(err) }
	os.write_file(bool_path, '[true, 1.0, 0.0]') or { panic(err) }

	rep_nonnum, ok_nonnum := run_cli_oracle_check([nonnum_path, rhs_ok_path])
	assert !ok_nonnum, 'expected non-numeric vector fail, got ${rep_nonnum}'
	assert rep_nonnum.contains('"invalid_lhs_json"')

	rep_bool, ok_bool := run_cli_oracle_check([bool_path, rhs_ok_path])
	assert !ok_bool, 'expected bool vector fail, got ${rep_bool}'
	assert rep_bool.contains('"invalid_lhs_json"')
}
