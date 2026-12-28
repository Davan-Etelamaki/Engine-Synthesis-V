// Scope: Unit and sabotage tests for PreflightRegistry, JSONL smoke replay, canonicalize_json, and structural_json_diff (A2-T21).
// Targets: new_preflight_registry, PreflightRegistry.run_all, replay_smoke_jsonl, canonicalize_json, structural_json_diff.
// Invariants: fail-closed on any .fail check or duplicate name, strict monotone iteration & termination matching, key-sorted -0->0 canonicalization, exact structural diff paths.
module contracts

fn test_preflight_registry_pass_warn_fail_and_duplicate_rejection() {
	mut reg := new_preflight_registry()
	reg.register('disk_space', fn () PreflightCheckResult {
		return PreflightCheckResult{ name: 'disk_space', status: .pass, detail: 'ok' }
	}) or { panic(err) }
	reg.register('cache_warm', fn () PreflightCheckResult {
		return PreflightCheckResult{ name: 'cache_warm', status: .warn, detail: 'cold' }
	}) or { panic(err) }
	r_ok := reg.run_all()
	assert r_ok.ok && r_ok.pass_count == 1 && r_ok.warn_count == 1 && r_ok.fail_count == 0

	// Duplicate registration must fail closed.
	if _ := reg.register('disk_space', fn () PreflightCheckResult {
		return PreflightCheckResult{ name: 'disk_space', status: .pass }
	}) {
		assert false, 'duplicate preflight check must be rejected'
	}

	// Any .fail check flips overall report to ok=false.
	reg.register('auth_scope', fn () PreflightCheckResult {
		return PreflightCheckResult{ name: 'auth_scope', status: .fail, detail: 'missing' }
	}) or { panic(err) }
	r_bad := reg.run_all()
	assert !r_bad.ok && r_bad.pass_count == 1 && r_bad.warn_count == 1 && r_bad.fail_count == 1

	// Capacity bound must fail closed once max_preflight_checks is reached.
	mut full_reg := new_preflight_registry()
	for i := 0; i < max_preflight_checks; i++ {
		full_reg.register('chk_${i}', fn () PreflightCheckResult {
			return PreflightCheckResult{ name: 'ok', status: .pass }
		}) or { panic(err) }
	}
	if _ := full_reg.register('chk_overflow', fn () PreflightCheckResult {
		return PreflightCheckResult{ name: 'overflow', status: .pass }
	}) {
		assert false, 'overflow preflight check must be rejected'
	}
}

fn test_replay_smoke_jsonl_positive_and_sabotage() {
	trace := '{"iteration":1,"state":{"b":2,"a":1}}\n' +
		'{"iteration":2,"state":{"a":1,"b":2},"termination":"completed"}\n'
	res := replay_smoke_jsonl(trace, SmokeExpectation{
		expected_iterations:  2
		expected_termination: 'completed'
	}) or { panic(err) }
	assert res.iterations == 2
	assert res.termination == 'completed'
	assert res.last_state == '{"a":1,"b":2}'

	// Wrong iteration count, wrong termination, non-monotone step, malformed JSONL all fail.
	if _ := replay_smoke_jsonl(trace, SmokeExpectation{ expected_iterations: 3, expected_termination: 'completed' }) {
		assert false, 'iteration count mismatch must reject'
	}
	if _ := replay_smoke_jsonl(trace, SmokeExpectation{ expected_iterations: 2, expected_termination: 'aborted' }) {
		assert false, 'termination mismatch must reject'
	}
	bad_step := '{"iteration":1,"termination":"completed"}\n{"iteration":3,"termination":"completed"}\n'
	if _ := replay_smoke_jsonl(bad_step, SmokeExpectation{ expected_iterations: 2, expected_termination: 'completed' }) {
		assert false, 'non-monotone iteration must reject'
	}
	if _ := replay_smoke_jsonl('{not-json}\n', SmokeExpectation{ expected_iterations: 1, expected_termination: 'completed' }) {
		assert false, 'malformed JSONL must reject'
	}
}

fn test_canonicalize_json_and_structural_diff() {
	c1 := canonicalize_json(' { "b" : [ 1 , -0 , { "z": true, "a": "x" } ] , "a" : 2 } ') or {
		panic(err)
	}
	c2 := canonicalize_json('{"a":2,"b":[1,0,{"a":"x","z":true}]}') or { panic(err) }
	assert c1 == c2
	assert c1 == '{"a":2,"b":[1,0,{"a":"x","z":true}]}'

	eq := structural_json_diff('{"b":2,"a":1}', '{"a":1,"b":2}') or { panic(err) }
	assert eq.equal && eq.diffs.len == 0

	df := structural_json_diff('{"keep":1,"drop":2,"mod":3,"arr":[1,2]}',
		'{"keep":1,"add":4,"mod":9,"arr":[1,2,3]}') or { panic(err) }
	assert !df.equal
	assert 'added:add' in df.diffs
	assert 'removed:drop' in df.diffs
	assert 'changed:mod' in df.diffs
	assert 'len:arr:2!=3' in df.diffs
}
