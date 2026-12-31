// Scope: Unit tests for gate_scan/escape verifying rca_t_skip_line classification,
// Gate X4 function-rename handling, and fail-closed run_escape_rca behavior.
module escape

import os

fn test_rca_t_skip_line_classification() {
	// Positive (legitimate non-launch lines)
	assert rca_t_skip_line('cur_sha="\$(sha256_file "\${repo}/bin/engine-synthesis")"')
	assert rca_t_skip_line('sha256_file "\${repo}/bin/engine-synthesis"')
	assert rca_t_skip_line('atomic_copy_verified "\${src}" "\${repo}/bin/engine-synthesis"')
	assert rca_t_skip_line('copied_eng="\$(atomic_copy_verified "\${rb_dir}/engine-synthesis" "\${repo}/bin/engine-synthesis" "0755")" || return 1')
	assert rca_t_skip_line('if [[ "\$unit" == *weight-keeper* ]]; then')
	assert rca_t_skip_line('if (( saw_sep != 1 )) || [[ -z "\$unit" ]] || [[ "\$unit" == *weight-keeper* ]]; then')
	assert rca_t_skip_line(') && grep -qF "restart -- engine-synthesis-prod.service" "\${tmp}/systemctl.log" && [[ "\$(sha256_file "\${tmp}/bin/engine-synthesis")" == "\$bin_eng_before" ]]; then')
	assert rca_t_skip_line('[[ -f "\${repo}/bin/engine-synthesis" ]] || { echo "ERROR: missing \${repo}/bin/engine-synthesis" >&2; return 1; }')
	assert rca_t_skip_line('[[ -f "\${bin_path}" ]] || { echo "FAIL [build] absent:bin/engine-synthesis" >&2; return 1; }')
	assert rca_t_skip_line('--weight-keeper|--weight-keeper-mode|--weight-keeper=*)')
	assert rca_t_skip_line('*"/bin/engine-synthesis --serve"*) : ;;             # deployed entrypoint: expected')
	assert rca_t_skip_line('bash -c \'exec -a weight-keeper bash -c "cat \\"\\\$1\\" >/dev/null" _ "\$1" --port 8888\' _ "\$neg_fifo" </dev/null &')
	assert rca_t_skip_line('wait_neg_exec "\$neg_pid" "weight-keeper" || cmd_neg_ok=0')

	// Negative (real launches and adversarial bypass attempts MUST remain caught)
	assert !rca_t_skip_line('./bin/engine-synthesis --port 8888 &')
	assert !rca_t_skip_line('bin/engine-synthesis --serve')
	assert !rca_t_skip_line('nohup ./bin/engine-synthesis --serve &')
	assert !rca_t_skip_line('setsid nohup ./bin/engine-synthesis --serve >>/tmp/es.log 2>&1 &')
	assert !rca_t_skip_line('evil="\$(bin/engine-synthesis --serve)"')
	assert !rca_t_skip_line('copied_eng="\$(atomic_copy_verified a b; ./bin/engine-synthesis --serve)"')
	assert !rca_t_skip_line('copied_eng="\$(atomic_copy_verified a b)" && ./bin/engine-synthesis --serve')
	assert !rca_t_skip_line('copied_eng="\$(atomic_copy_verified "\$(./bin/engine-synthesis --serve)" b)"')
	assert !rca_t_skip_line('if [[ "\$unit" == *weight-keeper* ]]; then ./bin/engine-synthesis --serve; fi')
	assert !rca_t_skip_line('[[ "\$(./bin/engine-synthesis --serve)" == "ok" ]]')
	assert !rca_t_skip_line('[[ "\$x" == "y" ]] && ./bin/engine-synthesis --serve')
	assert !rca_t_skip_line('[[ -f "\${repo}/bin/engine-synthesis" ]] || { echo "x"; ./bin/engine-synthesis --serve; }')
	assert !rca_t_skip_line('[[ -f x ]] || { echo "\$(./bin/engine-synthesis --serve)"; return 1; }')
	assert !rca_t_skip_line('[[ -f "\${repo}/bin/engine-synthesis" ]] || { echo "x" & return 1; }')
	assert !rca_t_skip_line('[[ -f "\${repo}/bin/engine-synthesis" ]] || { echo "x" 2>&1 & return 1; }')
	assert !rca_t_skip_line('[[ -f "\${repo}/bin/engine-synthesis" ]] || { echo "x" >(cat); return 1; }')
	assert !rca_t_skip_line('[[ -f "\${repo}/bin/engine-synthesis" ]] || { echo "x" <(cat); return 1; }')
	assert !rca_t_skip_line('copied_eng="\$(atomic_copy_verified <(cat x) "\${repo}/bin/engine-synthesis")"')
	assert !rca_t_skip_line('copied_eng="\$(atomic_copy_verified >(cat) "\${repo}/bin/engine-synthesis")"')
	assert !rca_t_skip_line('copied_eng="\$(atomic_copy_verified (echo x) "\${repo}/bin/engine-synthesis")"')
	assert !rca_t_skip_line('[[ -f <(echo weight-keeper) ]]')
	assert !rca_t_skip_line('[[ -f >(echo weight-keeper) ]]')
	assert !rca_t_skip_line('--weight-keeper) ./bin/engine-synthesis --serve ;;')
	assert !rca_t_skip_line('--weight-keeper|--weight-keeper=*) ;; ./bin/engine-synthesis --serve')
	assert !rca_t_skip_line('"weight-keeper") ;; ./bin/engine-synthesis --serve')
	assert !rca_t_skip_line('--weight-keeper=\$(./bin/engine-synthesis --serve))')
	assert !rca_t_skip_line("bash -c 'exec -a weight-keeper ./bin/weight-keeper --serve' &")
	assert !rca_t_skip_line('bash -c \'exec -a weight-keeper bash -c "cat \\"\\\$1\\"; ./bin/engine-synthesis --serve"\' _ "\$f" </dev/null &')
	assert !rca_t_skip_line('bash -c \'exec -a weight-keeper bash -c "cat \\"\\\$1\\" >/dev/null" _ "\$1"\' _ "\$f" # </dev/null')
	assert !rca_t_skip_line('bash -c \'exec -a weight-keeper bash -c "cat \\"\\\$1\\" >/dev/null" _ "\$1"\' _ "\$f" </dev/null & evil')
	assert !rca_t_skip_line('wait_neg_exec "\$neg_pid" "weight-keeper"; ./bin/engine-synthesis --serve')
	assert !rca_t_skip_line('wait_neg_exec "\$neg_pid" "weight-keeper" || ./bin/engine-synthesis --serve')
	assert !rca_t_skip_line('wait_neg_exec "\$neg_pid" "weight-keeper" | ./bin/engine-synthesis --serve')
	assert !rca_t_skip_line('wait_neg_exec "\$neg_pid" "weight-keeper" &')
	assert !rca_t_skip_line('wait_neg_exec "\$neg_pid" "weight-keeper" <(cat x)')
	assert !rca_t_skip_line('wait_neg_exec "\$neg_pid" "weight-keeper" >(cat)')
}

fn write_x_fixture(root string, session_src string) ! {
	os.mkdir_all(os.join_path(root, 'web'))!
	os.mkdir_all(os.join_path(root, 'src/diffusion/engine'))!
	os.mkdir_all(os.join_path(root, 'src/server/image_agent'))!
	os.mkdir_all(os.join_path(root, 'src/cognition/parser'))!
	os.write_file(os.join_path(root, 'web/admin.js'), 'const d = { max_turns: 0 };\n')!
	os.write_file(os.join_path(root, 'src/diffusion/engine/engine_wiring.v'),
		'fn free_active_gpu_runtimes() {\n\tdetach_runtime_stream(active_qwen_rt.stream)\n\tactive_qwen_rt.free()\n}\n')!
	os.write_file(os.join_path(root, 'src/server/image_agent/image_agent_session.v'), session_src)!
	os.write_file(os.join_path(root, 'src/cognition/parser/stream_parser.v'),
		'fn drain_mistral_v15_tool() {\n\t_ = is_valid_mistral_v15_tool_name(name)\n}\n')!
}

fn test_gate_x4_checks_for_choice_and_legacy_ex() {
	base := os.join_path(os.vtmp_dir(), 'es_gate_scan_x4_test_${os.getpid()}')
	defer {
		os.rmdir_all(base) or {}
	}
	good_for_choice := os.join_path(base, 'good_for_choice')
	write_x_fixture(good_for_choice,
		'pub fn build_agent_upstream_request_json_with_state() string {\n\treturn build_agent_upstream_request_json_for_choice()\n}\nfn build_agent_upstream_request_json_for_choice() string {\n\treturn \',"reasoning_content":""\'\n}\nfn exec_tc() {\n\tif exec_out.ok {\n\t\trecord_agent_mutating_call_fingerprint()\n\t}\n}\n') or {
		assert false, err.str()
		return
	}
	mut c1 := RcaRepoCache{
		root: good_for_choice
	}
	assert rca_ext_check_x(mut c1)

	bad_for_choice := os.join_path(base, 'bad_for_choice')
	write_x_fixture(bad_for_choice,
		'pub fn build_agent_upstream_request_json_with_state() string {\n\treturn build_agent_upstream_request_json_for_choice()\n}\nfn build_agent_upstream_request_json_for_choice() string {\n\treturn ""\n}\nfn exec_tc() {\n\tif exec_out.ok {\n\t\trecord_agent_mutating_call_fingerprint()\n\t}\n}\n') or {
		assert false, err.str()
		return
	}
	mut c2 := RcaRepoCache{
		root: bad_for_choice
	}
	assert !rca_ext_check_x(mut c2)

	good_legacy := os.join_path(base, 'good_legacy')
	write_x_fixture(good_legacy,
		'fn build_agent_upstream_request_json_ex() string {\n\treturn \',"reasoning_content":""\'\n}\nfn exec_tc() {\n\tif exec_out.ok {\n\t\trecord_agent_mutating_call_fingerprint()\n\t}\n}\n') or {
		assert false, err.str()
		return
	}
	mut c3 := RcaRepoCache{
		root: good_legacy
	}
	assert rca_ext_check_x(mut c3)

	bad_legacy := os.join_path(base, 'bad_legacy')
	write_x_fixture(bad_legacy,
		'fn build_agent_upstream_request_json_ex() string {\n\treturn ""\n}\nfn exec_tc() {\n\tif exec_out.ok {\n\t\trecord_agent_mutating_call_fingerprint()\n\t}\n}\n') or {
		assert false, err.str()
		return
	}
	mut c4 := RcaRepoCache{
		root: bad_legacy
	}
	assert !rca_ext_check_x(mut c4)

	missing_both := os.join_path(base, 'missing_both')
	write_x_fixture(missing_both,
		'fn exec_tc() {\n\tif exec_out.ok {\n\t\trecord_agent_mutating_call_fingerprint()\n\t}\n}\n') or {
		assert false, err.str()
		return
	}
	mut c5 := RcaRepoCache{
		root: missing_both
	}
	assert !rca_ext_check_x(mut c5)

	bad_for_choice_good_legacy := os.join_path(base, 'bad_for_choice_good_legacy')
	write_x_fixture(bad_for_choice_good_legacy,
		'fn build_agent_upstream_request_json_for_choice() string {\n\treturn ""\n}\nfn build_agent_upstream_request_json_ex() string {\n\treturn \',"reasoning_content":""\'\n}\nfn exec_tc() {\n\tif exec_out.ok {\n\t\trecord_agent_mutating_call_fingerprint()\n\t}\n}\n') or {
		assert false, err.str()
		return
	}
	mut c6 := RcaRepoCache{
		root: bad_for_choice_good_legacy
	}
	assert !rca_ext_check_x(mut c6)
}

fn test_run_escape_rca_fails_closed_on_empty_repo() {
	dir := os.join_path(os.vtmp_dir(), 'es_gate_scan_escape_test_${os.getpid()}')
	os.mkdir_all(dir) or { assert false }
	defer {
		os.rmdir_all(dir) or {}
	}
	rc := run_escape_rca(dir, false, true)
	assert rc != 0
}
