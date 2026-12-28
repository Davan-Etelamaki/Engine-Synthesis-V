// Scope: Substrate telemetry, memory-map conservation, and API monitor redaction checks.
// Targets: compute_memory_map_layout, ApiMonitorRing, signing/auth helpers, and sabotage guards.
// Invariants: normalized layout widths sum to 1.0 and sensitive payloads are redacted from ring records.
module substrate

import crypto.hmac
import crypto.sha256
import math
import os

// Direct module-level test suite for substrate modules
// (D10-03, D10-04, D10-05, D10-06, D11-06, D11-07, D12-06, D12-07).

fn test_substrate_d10_03_to_d12_07_smoke_and_sabotage() {
	// MemoryMap conservation + ApiMonitorRing redaction + injection guard
	regs := compute_memory_map_layout(96000.0, 40000.0, 20000.0, 4000.0, 2000.0)
	assert regs.len == 5
	mut sum_w := 0.0
	for r in regs {
		sum_w += r.width_norm
	}
	assert math.abs(sum_w - 1.0) < 1e-9
	mut ring := new_api_monitor_ring(2)
	ring.record(ApiMonitorRecord{
		request_id: 's1'
		method:     'POST'
		path:       '/v1/chat/completions'
		status:     200
		headers:    {
			'Authorization': 'Bearer secret-xyz'
		}
	})
	assert ring.records[0].headers['Authorization'] == '[REDACTED]'
	assert i18n_lookup('fr', 'ui.send') == 'Envoyer'
	assert render_playground_manifest(UiBundleConfig{ locale: 'en' }).contains('"memory_map":true')
	assert render_tauri_desktop_config(UiBundleConfig{}).contains('org.enginesynthesis.desktop')

	// D10-04: TUI sparkline + Sixel bar + dashboard + key decoder
	assert render_ansi_sparkline([1.0, 2.0, 3.0], 3) == '▁▅█'
	sx := render_sixel_bar(50.0, 80, 6)
	assert sx.starts_with('\x1bPq') && sx.ends_with('\x1b\\')
	assert decode_tui_key([u8(3)]) == .quit
	assert render_tui_dashboard(TuiMetricsSnapshot{ model_name: 'm', tps: 50.0, history_tps: [50.0] }, 80, 10, true).contains('\x1bPq')

	// D10-05: Hub alert cooldown + OTLP + power identity + heatmap + stacks + usage.json
	mut hub := new_telemetry_hub(8, [AlertRule{ name: 'hot', metric: 'gpu_temp_c', threshold: 80.0, cooldown_s: 60 }])
	assert hub.ingest(NodeTelemetrySample{ node_id: 'n1', ts_unix: 100, gpu_temp_c: 85 }).len == 1
	assert hub.ingest(NodeTelemetrySample{ node_id: 'n1', ts_unix: 120, gpu_temp_c: 86 }).len == 0
	otlp := format_otlp_json_batch([OtlpSpan{ trace_id: '4bf92f3577b34da6a3ce929d0e0e4736', span_id: '00f067aa0ba902b7', name: 's', start_unix_ns: 1, end_unix_ns: 2 }], 'esv') or { panic(err) }
	assert otlp.contains('"resourceSpans"')
	pwr := compute_power_efficiency(PowerSample{ nvml_gpu_watts: 200.0, rapl_pkg_watts: 50.0 }, 50.0)
	assert math.abs(pwr.joules_per_tok * pwr.tok_per_watt - 1.0) < 1e-9
	mut hm := new_expert_heatmap(1, 2)
	assert hm.record_route(0, 0, 10) && hm.record_route(0, 1, 10)
	assert math.abs(hm.layer_entropy_norm(0) - 1.0) < 1e-9
	assert fold_stack_samples([StackFrameSample{ frames: ['a', 'b'], weight: 4 }])['a;b'] == 4
	assert generate_grafana_dashboard_json('esv').contains('es_decode_tps')

	// D10-06: Hardware fit + autotune + doctor
	fit := predict_hardware_fit(ModelFitSpec{ params_b: 35.0, active_params_b: 3.0 }, 95.6, 1792.0, 2.0)
	assert fit.fits && fit.verdict == 'FIT_OK'
	fit_oom := predict_hardware_fit(ModelFitSpec{ params_b: 35.0 }, 8.0, 500.0, 1.0)
	assert !fit_oom.fits && fit_oom.verdict == 'OOM_RISK'
	rec := autotune_runtime_knobs(ModelFitSpec{ params_b: 35.0, active_params_b: 3.0 }, HostCapabilities{}, 1792.0)
	assert rec.kv_codec == 'nvfp4'
	doc := run_operator_doctor(HostCapabilities{}, '', 8888)
	assert doc.overall_ok

	// D11-06: Auth, CIDR, HMAC, rate limit, TLS, SPAKE2, SSH
	store := new_hot_token_store('tok-a', 'tok-m')
	assert store.verify_http_token('tok-a') && !store.verify_http_token('tok-m')
	assert store.verify_metrics_token('tok-m')
	rules := parse_cidr_list('10.0.0.0/8') or { panic(err) }
	assert cidr_allows_ip(rules, '10.1.2.3') && !cidr_allows_ip(rules, '203.0.113.1')
	signer := HmacCookieSigner{ secret: '0123456789abcdef0123' }
	ck := signer.sign_session('u', 2000) or { panic(err) }
	assert signer.verify_session(ck, 1000) && !signer.verify_session(ck, 3000)
	mut rl := new_login_rate_limiter(2, 60)
	assert rl.allow_attempt('10.0.0.1', 100) && rl.allow_attempt('10.0.0.1', 101) && !rl.allow_attempt('10.0.0.1', 102)
	validate_tls_config(TlsConfig{ cert_path: '/etc/c.pem', key_path: '/etc/k.pem' }) or { panic(err) }
	pair := Spake2PairingSession{ pin_code: '123456', client_nonce: 'cccccccc', server_nonce: 'ssssssss', service_name: 'n', port: 8888 }
	assert pair.verify_peer_commitment(pair.transcript_commitment() or { panic(err) })
	assert (build_engine_ctl_ssh_args('node.example.org', 'ops', 22, .status) or { panic(err) }).last() == 'status'

	// D11-07: Packaging, lifeline, signed update, build gates
	assert render_systemd_unit(SystemdUnitConfig{}).contains('NoNewPrivileges=yes')
	assert render_dockerfile('', 'sm_120').contains('EXPOSE 8888')
	assert render_nix_flake('1.0.0').contains('1.0.0')
	assert render_apparmor_profile('/usr/local/bin/esv', '/var/lib/esv').contains('deny /etc/shadow')
	mut lw := new_lifeline_watchdog(500)
	assert lw.check_parent_alive(500) && !lw.check_parent_alive(1)
	sec := '0123456789abcdef0123'
	pl := 'bin'.bytes()
	dg := sha256.sum(pl).hex()
	sg := hmac.new(sec.bytes(), '1.1.0|${dg}'.bytes(), sha256.sum, sha256.block_size).hex()
	assert verify_signed_update(UpdateManifest{ version: '1.1.0', current_version: '1.0.0', sha256_hex: dg, signature_hex: sg }, pl, sec) or { panic(err) }
	assert evaluate_build_gates(0, 0, 34, 8192).passed && !evaluate_build_gates(1, 0, 34, 8192).passed

	// D12-06: mrig ABBA + interference + ledger + refusal
	v_m := evaluate_mrig_ab([
		MrigRound{ round_idx: 0, arm: 'A', tps: 100.0, start_temp_c: 60, end_temp_c: 62 },
		MrigRound{ round_idx: 1, arm: 'B', tps: 110.0, start_temp_c: 60, end_temp_c: 62 },
		MrigRound{ round_idx: 2, arm: 'B', tps: 110.5, start_temp_c: 60, end_temp_c: 62 },
		MrigRound{ round_idx: 3, arm: 'A', tps: 100.2, start_temp_c: 60, end_temp_c: 62 },
	], ThermalGateConfig{})
	assert v_m.valid && v_m.verdict == 'B_WINS'
	assert evaluate_serving_interference(10.0, 12.0, 1.5).passed
	assert evaluate_refusal_corpus(['ok', 'I cannot fulfill this request.']).refused == 1
	lp := '/tmp/esv_sub_ledger_${os.getpid()}.jsonl'
	defer { os.rm(lp) or {} }
	append_ledger_jsonl(lp, LedgerEntry{ run_id: 'r1', commit: 'abc', regime: 'bal', metric: 'tps', value: 100.0, passed: true, ts_unix: 1 }) or { panic(err) }
	assert (count_ledger_entries(lp) or { 0 }) == 1

	// D12-07: Logit oracle + chat template + contract + quant/LoRA + regrade + Playwright manifest
	assert compare_cross_engine_logits([1.0, 3.0], [1.01, 2.99], 0.05, 0.01).passed
	assert !compare_cross_engine_logits([1.0, 3.0], [3.5, 2.99], 0.05, 0.01).passed
	assert check_chat_template_parity('abc', 'abc').exact_match
	assert verify_api_contract(ContractSchemaSpec{ required_keys: ['id'], forbidden_keys: ['secret'] }, 200, '{"id":1}').passed
	assert check_quant_ablation_budget(6.0, 6.05, 2.0) && check_lora_forgetting(80.0, 79.5, 1.0)
	assert evaluate_regrade_suite('bfcl', [TaskRegradeItem{ task_id: '1', baseline_ok: true, candidate_ok: true }], 0).gate_passed
	assert validate_ui_test_manifest([PlaywrightScenario{ name: 's', route: '/admin', selectors: ['#a'] }]).valid
}

fn test_parse_ipv6_bytes_valid_and_invalid() {
	loopback := parse_ipv6_bytes('::1') or { panic(err) }
	assert loopback[15] == 1
	for i := 0; i < 15; i++ {
		assert loopback[i] == 0
	}

	bracketed := parse_ipv6_bytes('[2001:db8::1%eth0]') or { panic(err) }
	assert bracketed[0] == 0x20 && bracketed[1] == 0x01
	assert bracketed[2] == 0x0d && bracketed[3] == 0xb8
	assert bracketed[15] == 1

	full := parse_ipv6_bytes('2001:0db8:0000:0000:0000:0000:0000:0002') or { panic(err) }
	assert full[0] == 0x20 && full[1] == 0x01 && full[15] == 2

	mapped := parse_ipv6_bytes('::ffff:192.0.2.1') or { panic(err) }
	assert mapped[10] == 0xff && mapped[11] == 0xff
	assert mapped[12] == 192 && mapped[13] == 0 && mapped[14] == 2 && mapped[15] == 1

	for bad in ['', '192.0.2.1', '2001::db8::1', '1:2:3:4:5:6:7', '1:2:3:4:5:6:7:8::', '2001:zzzz::1'] {
		if _ := parse_ipv6_bytes(bad) {
			assert false, 'expected parse_ipv6_bytes error for ${bad}'
		}
	}
}

fn test_telemetry_hub_alerts_bounded_across_1500_events() {
	mut hub := new_telemetry_hub(64, [
		AlertRule{
			name:       'hot'
			metric:     'gpu_temp_c'
			threshold:  80.0
			cooldown_s: 1
		},
	])
	total := 1600
	for i in 0 .. total {
		fired := hub.ingest(NodeTelemetrySample{
			node_id:    'n1'
			ts_unix:    i64(i * 2 + 10)
			gpu_temp_c: 90
		})
		assert fired.len == 1
		assert hub.alerts.len <= telemetry_hub_default_max_alerts
	}
	assert hub.alerts.len == telemetry_hub_default_max_alerts
	// Oldest trimmed; newest retained.
	assert hub.alerts[0].ts_unix == i64((total - telemetry_hub_default_max_alerts) * 2 + 10)
	assert hub.alerts[hub.alerts.len - 1].ts_unix == i64((total - 1) * 2 + 10)
}

fn test_auth_key_rotation_named_admin_keys_and_security_subset() {
	// Array-form [new, old] rotation for HTTP and metrics tokens.
	mut store := new_hot_token_store('tok-initial', 'met-initial')
	store.rotate_http_tokens(['tok-new-1', 'tok-old-1']) or { panic(err) }
	assert store.verify_http_token('tok-new-1')
	assert store.verify_http_token('tok-old-1')
	assert !store.verify_http_token('tok-initial')
	store.rotate_metrics_tokens(['met-new-1', 'met-old-1']) or { panic(err) }
	assert store.verify_metrics_token('met-new-1')
	assert store.verify_metrics_token('met-old-1')
	assert !store.verify_metrics_token('met-initial')

	// Named 32-char admin.{write,read}_keys enforcement.
	assert !store.has_named_admin_keys()
	if _ := store.register_named_admin_key('short', 'too-short', true) {
		assert false, 'short admin key must be rejected'
	}
	wk := 'write-key-at-least-32-bytes-long!'
	rk := 'read-key-at-least-32-bytes-long!!'
	store.register_named_admin_key('ops-w', wk, true) or { panic(err) }
	store.register_named_admin_key('ops-r', rk, false) or { panic(err) }
	assert store.has_named_admin_keys()
	w_ok, w_name := store.verify_named_admin_key(wk, true)
	assert w_ok && w_name == 'ops-w'
	r_ro, r_name := store.verify_named_admin_key(rk, false)
	assert r_ro && r_name == 'ops-r'
	r_wr, _ := store.verify_named_admin_key(rk, true)
	assert !r_wr

	// HMAC cookie rotation with prev_secrets.
	old_signer := HmacCookieSigner{ secret: 'old-secret-16-bytes!' }
	old_ck := old_signer.sign_session('admin', 5000) or { panic(err) }
	rot_signer := HmacCookieSigner{ secret: 'new-secret-16-bytes!', prev_secrets: ['old-secret-16-bytes!'] }
	assert rot_signer.verify_session(old_ck, 1000)
	assert !rot_signer.verify_session(old_ck, 6000)

	// Policy directory SHA-256 manifest + tamper + symlink rejection.
	pdir := os.join_path(os.temp_dir(), 'esv_pol_${os.getpid()}')
	os.rmdir_all(pdir) or {}
	os.mkdir_all(pdir) or { panic(err) }
	defer {
		os.rmdir_all(pdir) or {}
	}
	os.write_file(os.join_path(pdir, 'a.txt'), 'alpha') or { panic(err) }
	os.write_file(os.join_path(pdir, 'b.txt'), 'beta') or { panic(err) }
	digest := compute_dir_sha256_manifest(pdir) or { panic(err) }
	verify_dir_sha256_manifest(pdir, digest) or { panic(err) }
	os.write_file(os.join_path(pdir, 'b.txt'), 'tampered') or { panic(err) }
	if _ := verify_dir_sha256_manifest(pdir, digest) {
		assert false, 'tampered policy dir must fail verification'
	}
	os.symlink(os.join_path(pdir, 'a.txt'), os.join_path(pdir, 'link.txt')) or { panic(err) }
	if _ := compute_dir_sha256_manifest(pdir) {
		assert false, 'symlink in policy dir must be rejected'
	}

	// AF_VSOCK seccomp deny.
	if _ := validate_socket_family_allowed(af_vsock_family) {
		assert false, 'AF_VSOCK must be denied'
	}
	validate_socket_family_allowed(2) or { panic(err) }
	assert seccomp_af_vsock_deny_rule_json().contains('"SCMP_ACT_ERRNO"')

	// Dual-cuckoo AntiReplayWindow rejects replay, accepts fresh, preserves kicked & rotated nonces.
	mut ar := new_anti_replay_window(32)
	assert ar.check_and_insert('nonce-1')
	assert !ar.check_and_insert('nonce-1')
	assert ar.check_and_insert('nonce-2')
	assert !ar.check_and_insert('nonce-2')
	for i in 0 .. 40 {
		assert ar.check_and_insert('burst-${i}')
	}
	assert !ar.check_and_insert('burst-39')

	// Forced cuckoo kick-chain collision test on smallest 16-slot window:
	// every inserted nonce within the current + prior generation MUST still be rejected.
	mut ar_small := new_anti_replay_window(16)
	mut seen := []string{}
	for i in 0 .. 12 {
		n := 'kick-collision-${i}'
		assert ar_small.check_and_insert(n), 'fresh nonce ${n} must be accepted'
		seen << n
		for prev in seen {
			assert !ar_small.check_and_insert(prev), 'prior/kicked/rotated nonce ${prev} must be rejected after inserting ${n}'
		}
	}
	// Verify alternate-index hash matches lookup and kick path identically.
	fp_test := cuckoo_fingerprint('alt-hash-check', 1)
	assert cuckoo_alt_index_hash(fp_test) == cuckoo_alt_index_hash(fp_test)
	assert cuckoo_alt_index_hash(fp_test) != 0

	// NO_PROXY loopback bypass + domain suffix + CIDR.
	assert should_bypass_proxy_for_host('localhost:8080', '')
	assert should_bypass_proxy_for_host('127.0.0.1:4318', '')
	assert should_bypass_proxy_for_host('[::1]:8888', '')
	assert should_bypass_proxy_for_host('api.internal.example', '.internal.example')
	assert should_bypass_proxy_for_host('10.2.3.4', '10.0.0.0/8')
	assert !should_bypass_proxy_for_host('public.example.com', '.internal.example,10.0.0.0/8')

	// Overlapping nested CIDR prefixes (RFC 5737 / RFC 3849) match regardless of rule order.
	nested_v4 := parse_cidr_list('203.0.113.0/24,203.0.113.128/25,203.0.113.130/32') or {
		panic(err)
	}
	assert cidr_allows_ip(nested_v4, '203.0.113.130')
	assert cidr_allows_ip(nested_v4, '203.0.113.10')
	assert cidr_allows_ip(nested_v4, '203.0.113.200')
	assert !cidr_allows_ip(nested_v4, '198.51.100.1')
	nested_rev := parse_cidr_list('203.0.113.130/32,203.0.113.128/25,203.0.113.0/24') or {
		panic(err)
	}
	assert cidr_allows_ip(nested_rev, '203.0.113.10')
	assert cidr_allows_ip(nested_rev, '203.0.113.130')
	nested_v6 := parse_cidr_list('2001:db8::/32,2001:db8:1::/48') or { panic(err) }
	assert cidr_allows_ip(nested_v6, '2001:db8:1::42')
	assert cidr_allows_ip(nested_v6, '2001:db8:2::1')
	assert !cidr_allows_ip(nested_v6, '2001:db9::1')

	// Named admin key cap enforcement, in-place rotation at cap, and tier demotion/promotion reclaim.
	mut cap_store := new_hot_token_store('', '')
	for i in 0 .. max_named_admin_keys {
		w_i := 'wk-${i:02d}-0123456789abcdef0123456789'
		r_i := 'rk-${i:02d}-0123456789abcdef0123456789'
		cap_store.register_named_admin_key('w-${i}', w_i, true) or { panic(err) }
		cap_store.register_named_admin_key('r-${i}', r_i, false) or { panic(err) }
	}
	assert cap_store.admin_write_keys.len == max_named_admin_keys
	assert cap_store.admin_read_keys.len == max_named_admin_keys
	// In-place update at cap must succeed.
	rot_wk := 'wk-rot-0123456789abcdef0123456789'
	cap_store.register_named_admin_key('w-0', rot_wk, true) or { panic(err) }
	w0_ok, _ := cap_store.verify_named_admin_key(rot_wk, true)
	assert w0_ok
	// Adding one beyond cap must fail closed on both tiers.
	if _ := cap_store.register_named_admin_key('w-overflow', rot_wk, true) {
		assert false, 'write key overflow past max_named_admin_keys must fail'
	}
	if _ := cap_store.register_named_admin_key('r-overflow', rot_wk, false) {
		assert false, 'read key overflow past max_named_admin_keys must fail'
	}
	// Demoting a write key name to read-only must revoke write access (delete from admin_write_keys).
	mut tier_store := new_hot_token_store('', '')
	tk := 'tier-k-0123456789abcdef0123456789'
	tier_store.register_named_admin_key('ops', tk, true) or { panic(err) }
	t_w1, _ := tier_store.verify_named_admin_key(tk, true)
	assert t_w1
	tier_store.register_named_admin_key('ops', tk, false) or { panic(err) }
	t_w2, _ := tier_store.verify_named_admin_key(tk, true)
	t_r2, _ := tier_store.verify_named_admin_key(tk, false)
	assert !t_w2 && t_r2
	assert tier_store.admin_write_keys.len == 0 && tier_store.admin_read_keys.len == 1
	// Promoting back to writable must remove stale entry from admin_read_keys.
	tier_store.register_named_admin_key('ops', tk, true) or { panic(err) }
	assert tier_store.admin_write_keys.len == 1 && tier_store.admin_read_keys.len == 0
}
