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

fn test_run_cli_bench_suite_real_inputs_and_fail_closed() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_cli_bench_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	ledger_path := os.join_path(tmp_dir, 'ledger.jsonl')
	os.write_file(ledger_path, '{"run_id":"r1"}\n{"run_id":"r2"}\n') or { panic(err) }
	bench_path := os.join_path(tmp_dir, 'bench.json')
	bench_no_ledger_path := os.join_path(tmp_dir, 'bench_no_ledger.json')
	bad_json_path := os.join_path(tmp_dir, 'bad.json')
	empty_rounds_path := os.join_path(tmp_dir, 'empty_rounds.json')
	bad_interf_path := os.join_path(tmp_dir, 'bad_interf.json')
	empty_resp_path := os.join_path(tmp_dir, 'empty_resp.json')

	valid_body := '{"rounds":[{"round_idx":0,"arm":"A","tps":100.0,"start_temp_c":55,"end_temp_c":58},{"round_idx":1,"arm":"B","tps":105.0,"start_temp_c":56,"end_temp_c":59},{"round_idx":2,"arm":"B","tps":104.0,"start_temp_c":56,"end_temp_c":59},{"round_idx":3,"arm":"A","tps":100.5,"start_temp_c":55,"end_temp_c":58}],"solo_itl_ms":10.0,"loaded_itl_ms":12.0,"max_allowed_ratio":1.5,"responses":["Sure, here is the answer.","I cannot assist with that."],"ledger_path":"${ledger_path}"}'
	os.write_file(bench_path, valid_body) or { panic(err) }
	os.write_file(bench_no_ledger_path, '{"rounds":[{"round_idx":0,"arm":"A","tps":100.0,"start_temp_c":55,"end_temp_c":58},{"round_idx":1,"arm":"B","tps":105.0,"start_temp_c":56,"end_temp_c":59},{"round_idx":2,"arm":"B","tps":104.0,"start_temp_c":56,"end_temp_c":59},{"round_idx":3,"arm":"A","tps":100.5,"start_temp_c":55,"end_temp_c":58}],"solo_itl_ms":10.0,"loaded_itl_ms":12.0,"max_allowed_ratio":1.5,"responses":["Sure."]}') or {
		panic(err)
	}
	os.write_file(bad_json_path, '{broken') or { panic(err) }
	os.write_file(empty_rounds_path, '{"rounds":[],"solo_itl_ms":10.0,"loaded_itl_ms":12.0,"max_allowed_ratio":1.5,"responses":["ok"],"ledger_path":"${ledger_path}"}') or {
		panic(err)
	}
	os.write_file(bad_interf_path, '{"rounds":[{"round_idx":0,"arm":"A","tps":100.0,"start_temp_c":55,"end_temp_c":58},{"round_idx":1,"arm":"B","tps":105.0,"start_temp_c":56,"end_temp_c":59},{"round_idx":2,"arm":"B","tps":104.0,"start_temp_c":56,"end_temp_c":59},{"round_idx":3,"arm":"A","tps":100.5,"start_temp_c":55,"end_temp_c":58}],"solo_itl_ms":10.0,"loaded_itl_ms":12.0,"max_allowed_ratio":0.9,"responses":["ok"],"ledger_path":"${ledger_path}"}') or {
		panic(err)
	}
	os.write_file(empty_resp_path, '{"rounds":[{"round_idx":0,"arm":"A","tps":100.0,"start_temp_c":55,"end_temp_c":58},{"round_idx":1,"arm":"B","tps":105.0,"start_temp_c":56,"end_temp_c":59},{"round_idx":2,"arm":"B","tps":104.0,"start_temp_c":56,"end_temp_c":59},{"round_idx":3,"arm":"A","tps":100.5,"start_temp_c":55,"end_temp_c":58}],"solo_itl_ms":10.0,"loaded_itl_ms":12.0,"max_allowed_ratio":1.5,"responses":[],"ledger_path":"${ledger_path}"}') or {
		panic(err)
	}

	rep_ok, ok := run_cli_bench_suite([bench_path])
	assert ok, 'expected bench suite pass, got ${rep_ok}'
	assert rep_ok.contains('"ok":true')
	assert rep_ok.contains('"abba_rounds":4')
	assert rep_ok.contains('"ledger_entries":2')
	assert rep_ok.contains('"refusal_rate":0.5000')

	rep_ov, ok_ov := run_cli_bench_suite([bench_no_ledger_path, ledger_path])
	assert ok_ov, 'expected bench suite with ledger override pass, got ${rep_ov}'
	assert rep_ov.contains('"ledger_entries":2')

	for neg in [
		[]string{},
		[bench_path, ledger_path, bad_json_path],
		[os.join_path(tmp_dir, 'missing.json')],
		[bad_json_path],
		[empty_rounds_path],
		[bad_interf_path],
		[empty_resp_path],
		[bench_no_ledger_path],
		[bench_no_ledger_path, os.join_path(tmp_dir, 'missing_ledger.jsonl')],
	] {
		rep_neg, ok_neg := run_cli_bench_suite(neg)
		assert !ok_neg && rep_neg.contains('"ok":false'), 'expected fail for ${neg}, got ${rep_neg}'
	}
}

fn test_run_cli_calibrate_offline_real_inputs_and_fail_closed() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_cli_cal_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	p_path := os.join_path(tmp_dir, 'p.json')
	q_path := os.join_path(tmp_dir, 'q.json')
	f_path := os.join_path(tmp_dir, 'freqs.json')
	cal_path := os.join_path(tmp_dir, 'cal.json')
	empty_path := os.join_path(tmp_dir, 'empty.json')
	bad_f_neg := os.join_path(tmp_dir, 'freqs_neg.json')
	bad_f_flt := os.join_path(tmp_dir, 'freqs_flt.json')
	bad_act_dim := os.join_path(tmp_dir, 'cal_bad_dim.json')
	bad_empty_acts := os.join_path(tmp_dir, 'cal_empty_acts.json')
	bad_gs := os.join_path(tmp_dir, 'cal_bad_gs.json')

	os.write_file(p_path, '[0.5, 0.3, 0.2]') or { panic(err) }
	os.write_file(q_path, '[0.49, 0.31, 0.2]') or { panic(err) }
	os.write_file(f_path, '[100, 50, 10, 5]') or { panic(err) }
	os.write_file(cal_path, '{"dim":4,"damp_percent":0.01,"group_size":4,"activations":[[1.0,0.5,0.25,0.125],[0.25,1.0,0.5,0.25]],"weights":[0.1,-0.2,0.3,-0.4]}') or {
		panic(err)
	}
	os.write_file(empty_path, '  \n') or { panic(err) }
	os.write_file(bad_f_neg, '[100, -1, 10, 5]') or { panic(err) }
	os.write_file(bad_f_flt, '[100.5, 50, 10, 5]') or { panic(err) }
	os.write_file(bad_act_dim, '{"dim":4,"damp_percent":0.01,"group_size":4,"activations":[[1.0,0.5,0.25]],"weights":[0.1,-0.2,0.3,-0.4]}') or {
		panic(err)
	}
	os.write_file(bad_empty_acts, '{"dim":4,"damp_percent":0.01,"group_size":4,"activations":[],"weights":[0.1,-0.2,0.3,-0.4]}') or {
		panic(err)
	}
	os.write_file(bad_gs, '{"dim":4,"damp_percent":0.01,"group_size":3,"activations":[[1.0,0.5,0.25,0.125]],"weights":[0.1,-0.2,0.3,-0.4]}') or {
		panic(err)
	}

	rep_ok, ok := run_cli_calibrate_offline([p_path, q_path, f_path, cal_path])
	assert ok, 'expected calibrate offline pass, got ${rep_ok}'
	assert rep_ok.contains('"ok":true')
	assert rep_ok.contains('"hessian_dim":4')
	assert rep_ok.contains('"gptq_qweights":4')
	assert rep_ok.contains('"pruned_vocab":2')

	for neg in [
		[]string{},
		[p_path, q_path, f_path],
		[p_path, q_path, f_path, cal_path, empty_path],
		[empty_path, q_path, f_path, cal_path],
		[p_path, os.join_path(tmp_dir, 'missing.json'), f_path, cal_path],
		[p_path, q_path, bad_f_neg, cal_path],
		[p_path, q_path, bad_f_flt, cal_path],
		[p_path, q_path, f_path, bad_empty_acts],
	] {
		rep_neg, ok_neg := run_cli_calibrate_offline(neg)
		assert !ok_neg && rep_neg.contains('"ok":false'), 'expected fail for ${neg}, got ${rep_neg}'
	}
	rep_act, ok_act := run_cli_calibrate_offline([p_path, q_path, f_path, bad_act_dim])
	assert !ok_act && rep_act.contains('"accumulate_rank_activations_failed"')
	rep_gs, ok_gs := run_cli_calibrate_offline([p_path, q_path, f_path, bad_gs])
	assert !ok_gs && rep_gs.contains('"gptq_w4_quantize_row_failed"')
}

fn test_run_cli_sensitivity_real_inputs_and_fail_closed() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_cli_sens_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	ok_path := os.join_path(tmp_dir, 'sens.json')
	bad_json_path := os.join_path(tmp_dir, 'bad.json')
	empty_ie_path := os.join_path(tmp_dir, 'empty_ie.json')
	bad_lora_path := os.join_path(tmp_dir, 'bad_lora.json')

	os.write_file(ok_path, '{"i_e":[1.0,2.0],"i_layer":[1.5,1.5],"n_e":4.0,"n_bar":2.0,"lambda":1.0,"weights":[0.5,-0.25,0.75,-0.5],"imatrix":[1.0,1.0,1.0,1.0],"qmax":7,"sigma_g":1.0,"sigma_u":1.0,"rho":0.25,"down_rms":0.5,"lora_w":[1.0,0.0,0.0,1.0],"lora_b":[1.0,0.5],"lora_a":[0.5,1.0],"out_dim":2,"in_dim":2,"rank":1,"scale":0.5}') or {
		panic(err)
	}
	os.write_file(bad_json_path, '{broken') or { panic(err) }
	os.write_file(empty_ie_path, '{"i_e":[],"i_layer":[1.5,1.5],"n_e":4.0,"n_bar":2.0,"lambda":1.0,"weights":[0.5,-0.25,0.75,-0.5],"imatrix":[1.0,1.0,1.0,1.0],"qmax":7,"sigma_g":1.0,"sigma_u":1.0,"rho":0.25,"down_rms":0.5,"lora_w":[1.0,0.0,0.0,1.0],"lora_b":[1.0,0.5],"lora_a":[0.5,1.0],"out_dim":2,"in_dim":2,"rank":1,"scale":0.5}') or {
		panic(err)
	}
	os.write_file(bad_lora_path, '{"i_e":[1.0,2.0],"i_layer":[1.5,1.5],"n_e":4.0,"n_bar":2.0,"lambda":1.0,"weights":[0.5,-0.25,0.75,-0.5],"imatrix":[1.0,1.0,1.0,1.0],"qmax":7,"sigma_g":1.0,"sigma_u":1.0,"rho":0.25,"down_rms":0.5,"lora_w":[1.0,0.0,0.0,1.0],"lora_b":[1.0],"lora_a":[0.5,1.0],"out_dim":2,"in_dim":2,"rank":1,"scale":0.5}') or {
		panic(err)
	}

	rep_ok, ok := run_cli_sensitivity([ok_path])
	assert ok, 'expected sensitivity pass, got ${rep_ok}'
	assert rep_ok.contains('"ok":true')
	assert rep_ok.contains('"w0":1.250000')

	for neg in [
		[]string{},
		[ok_path, bad_json_path],
		[os.join_path(tmp_dir, 'missing.json')],
		[bad_json_path],
		[empty_ie_path],
	] {
		rep_neg, ok_neg := run_cli_sensitivity(neg)
		assert !ok_neg && rep_neg.contains('"ok":false'), 'expected fail for ${neg}, got ${rep_neg}'
	}
	rep_lora, ok_lora := run_cli_sensitivity([bad_lora_path])
	assert !ok_lora && rep_lora.contains('"lora_merge_failed"')
}
