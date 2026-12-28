// Scope: Positive and sabotage tests for CLI and doctor preflight integration
// over src/contracts validation helpers (canonical JSON, structural diff,
// JSONL smoke replay, release revision + pubkey pin, telemetry schema).
module main

import config
import os
import substrate

fn valid_cli_telemetry_json() string {
	return '{' +
		'"served_name":"engine-synthesis",' +
		'"epoch":1,' +
		'"active_slots":[],' +
		'"active_slot_count":0,' +
		'"active_jobs":0,' +
		'"requests_total":1,' +
		'"prompt_tokens_total":10,' +
		'"completion_tokens_total":5,' +
		'"last_decode_tps":50.0,' +
		'"last_prefill_tps":500.0,' +
		'"last_ttft_ms":10.0,' +
		'"kv_tiers":{"vram_pages_used":1,"vram_pages_total":16,"ram_pages":0,"disk_pages":0,"disk_tier_bytes":0,"radix_prefix_hits":0,"prefix_ram_hits":0,"prefix_disk_hits":0},' +
		'"gpu_health":null,' +
		'"ecu":{"mode":"auto","throttle_level":0,"target_max_batch":4,"chunk_size_scale":1.0,"reason":"ok"}' +
		'}'
}

fn test_evaluate_doctor_preflight_pass_and_fail() {
	cfg := config.RuntimeConfig{
		port:              8888
		max_batch_size:    1
		max_seq_len:       256
		chunk_size:        256
		shared_chunk_size: 256
		page_size:         256
	}
	ok_doc := substrate.DoctorReport{
		overall_ok: true
		checks:     [
			substrate.DoctorCheck{ name: 'gpu_driver', status: 'PASS', detail: 'ready' },
			substrate.DoctorCheck{ name: 'cache_warm', status: 'WARN', detail: 'cold' },
		]
	}
	pf_ok := evaluate_doctor_preflight(&cfg, &ok_doc) or { panic(err) }
	assert pf_ok.ok && pf_ok.pass_count == 2 && pf_ok.warn_count == 1 && pf_ok.fail_count == 0

	bad_doc := substrate.DoctorReport{
		overall_ok: false
		checks:     [
			substrate.DoctorCheck{ name: 'gpu_driver', status: 'FAIL', detail: 'missing' },
		]
	}
	pf_bad := evaluate_doctor_preflight(&cfg, &bad_doc) or { panic(err) }
	assert !pf_bad.ok && pf_bad.fail_count == 1

	unknown_doc := substrate.DoctorReport{
		overall_ok: false
		checks:     [
			substrate.DoctorCheck{ name: 'gpu_driver', status: 'BOGUS', detail: 'unknown' },
		]
	}
	pf_unk := evaluate_doctor_preflight(&cfg, &unknown_doc) or { panic(err) }
	assert !pf_unk.ok && pf_unk.fail_count == 1

	dup_doc := substrate.DoctorReport{
		overall_ok: true
		checks:     [
			substrate.DoctorCheck{ name: 'runtime_config', status: 'PASS', detail: 'dup' },
		]
	}
	if _ := evaluate_doctor_preflight(&cfg, &dup_doc) {
		assert false, 'duplicate preflight check must fail closed'
	}
}

fn test_contracts_cli_helpers_positive_and_sabotage() {
	tmp_dir := config.create_private_temp_dir('es_contracts_cli_test') or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or { eprintln('cleanup warning: ${err}') }
	}

	// canonicalize_json_file_cli + structural_json_diff_files_cli
	left := os.join_path(tmp_dir, 'left.json')
	right := os.join_path(tmp_dir, 'right.json')
	diff_f := os.join_path(tmp_dir, 'diff.json')
	os.write_file(left, '{ "b": -0, "a": 1 }') or { panic(err) }
	os.write_file(right, '{"a":1,"b":0}') or { panic(err) }
	os.write_file(diff_f, '{"a":2,"b":0}') or { panic(err) }
	canon := canonicalize_json_file_cli(left) or { panic(err) }
	assert canon == '{"a":1,"b":0}'
	eq, eq_msg := structural_json_diff_files_cli(left, right) or { panic(err) }
	assert eq && eq_msg.contains('equal=true')
	neq, neq_msg := structural_json_diff_files_cli(left, diff_f) or { panic(err) }
	assert !neq && neq_msg.contains('changed:a')

	// symlink refusal
	sym := os.join_path(tmp_dir, 'sym.json')
	os.symlink(left, sym) or { panic(err) }
	if _ := canonicalize_json_file_cli(sym) {
		assert false, 'symlink input must be rejected'
	}

	// replay_smoke_file_cli
	trace := os.join_path(tmp_dir, 'trace.jsonl')
	os.write_file(trace, '{"iteration":1}\n{"iteration":2,"termination":"completed"}\n') or { panic(err) }
	sr := replay_smoke_file_cli(trace, '2', 'completed') or { panic(err) }
	assert sr.contains('ok=true')
	if _ := replay_smoke_file_cli(trace, '3', 'completed') {
		assert false, 'mismatched smoke iteration count must fail'
	}

	// verify_release_revision_cli
	pin := '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef'
	rv := verify_release_revision_cli('1', '2', pin, pin.to_upper()) or { panic(err) }
	assert rv.contains('ok=true')
	if _ := verify_release_revision_cli('2', '2', pin, pin) {
		assert false, 'non-advancing revision must fail'
	}
	bad_pin := '0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdee'
	if _ := verify_release_revision_cli('1', '2', pin, bad_pin) {
		assert false, 'mismatched pubkey pin must fail'
	}

	// validate_telemetry_file_cli
	tel_ok := os.join_path(tmp_dir, 'tel_ok.json')
	tel_bad := os.join_path(tmp_dir, 'tel_bad.json')
	os.write_file(tel_ok, valid_cli_telemetry_json()) or { panic(err) }
	os.write_file(tel_bad, valid_cli_telemetry_json().replace('"epoch":1,', '"epoch":1,"extra":9,')) or { panic(err) }
	tv := validate_telemetry_file_cli(tel_ok) or { panic(err) }
	assert tv.contains('ok=true')
	if _ := validate_telemetry_file_cli(tel_bad) {
		assert false, 'unknown telemetry key must fail'
	}
}
