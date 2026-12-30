// Runtime telemetry and security tests: rotating request logs, extensions,
// verification watchdogs, web UI/TUI/OTLP, autotune, auth/TLS, packaging.
module integration

import cognition.parser
import config
import crypto.hmac
import crypto.sha256
import kv.core as kv_core
import math
import net.http as nhttp
import os
import es_cli
import server.http as srv_http
import server.security
import sys.telemetry

fn test_d11_04_rotating_request_log_copytruncate_and_page_cache_drop() {
	tmp := os.join_path(os.temp_dir(), 'es_w2e_d11_04_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// 1. Rotating JSONL logger with tight max_bytes (250 bytes) and max_backups=2.
	log_path := os.join_path(tmp, 'logs', 'requests.jsonl')
	mut logger := telemetry.new_request_logger(log_path, 250, 2)
	assert logger.enabled()
	for i := 0; i < 6; i++ {
		logger.log_entry(telemetry.RequestLogEntry{
			ts_unix_ms:        1700000000000 + i64(i)
			request_id:        'req-${i}'
			method:            'POST'
			path:              '/v1/chat/completions'
			status:            200
			prompt_tokens:     128 + i
			completion_tokens: 32
			cached_tokens:     64
			latency_ms:        12.5
			ttft_ms:           3.2
		}) or { panic('log_entry ${i} failed: ${err}') }
	}
	st := logger.stats()
	assert st.written_count == 6
	assert st.rotation_count >= 2
	assert os.is_file(log_path)
	assert os.is_file('${log_path}.1')
	assert os.is_file('${log_path}.2')
	assert !os.is_file('${log_path}.3'), 'max_backups=2 must not leave .3'

	// 2. Adversarial copytruncate test: external truncation to 0 bytes must not produce sparse holes.
	os.write_file(log_path, '') or { panic(err) }
	logger.log_entry(telemetry.RequestLogEntry{
		request_id: 'after-copytruncate'
		method:     'GET'
		path:       '/health'
		status:     200
	}) or { panic('post-copytruncate write failed: ${err}') }
	after_txt := os.read_file(log_path) or { panic(err) }
	assert after_txt.contains('"request_id":"after-copytruncate"')
	assert i64(after_txt.len) == logger.stats().current_bytes

	// 3. OS page-cache drop (posix_fadvise POSIX_FADV_DONTNEED) on model shard directory.
	model_dir := os.join_path(tmp, 'synth_model')
	os.mkdir_all(model_dir) or { panic(err) }
	os.write_file_array(os.join_path(model_dir, 'model-00001.safetensors'), []u8{len: 8192, init: u8(0xab)}) or {
		panic(err)
	}
	os.write_file_array(os.join_path(model_dir, 'weights.bin'), []u8{len: 4096, init: u8(0xcd)}) or {
		panic(err)
	}
	os.write_file(os.join_path(model_dir, 'config.json'), '{}') or { panic(err) }

	rep := telemetry.drop_model_dir_page_cache(model_dir)
	assert rep.files_dropped == 2
	assert rep.bytes_dropped == 8192 + 4096
	assert rep.errors == 0

	// Negative control: nonexistent file returns error.
	mut missing_err := false
	_ = telemetry.drop_file_page_cache(os.join_path(model_dir, 'missing.safetensors')) or {
		missing_err = true
		i64(0)
	}
	assert missing_err
}

struct TestWhiteLabelExt {
	tag string
}

fn (e TestWhiteLabelExt) name() string {
	return e.tag
}

fn (e TestWhiteLabelExt) on_request_start(mut ctx telemetry.RequestContext) bool {
	ctx.metadata['ext'] = e.tag
	if (ctx.headers['X-Block'] or { '' }) == '1' {
		ctx.reject_status = 451
		ctx.reject_reason = 'blocked by policy'
		return false
	}
	return true
}

fn (e TestWhiteLabelExt) on_request_complete(ctx telemetry.RequestContext, status int, latency_ms f64) {
	_ = ctx
	_ = status
	_ = latency_ms
}

fn test_d11_05_prefill_profiles_demo_tiny_and_request_extension() {
	// 1. All 4 prefill profiles + aliases + monotonic invariants.
	mut cfg := config.RuntimeConfig{}
	config.apply_prefill_profile(mut cfg, 'low_latency') or { panic(err) }
	assert cfg.prefill_profile == 'low_latency'
	assert cfg.chunk_size == 4096 && cfg.prefill_yield_chunks == 2 && cfg.sloweave_target_itl_ms == 50

	config.apply_prefill_profile(mut cfg, 'batch') or { panic(err) }
	assert cfg.prefill_profile == 'throughput'
	assert cfg.chunk_size == 32768 && cfg.prefill_yield_chunks == 0

	config.apply_prefill_profile(mut cfg, 'eco') or { panic(err) }
	assert cfg.prefill_profile == 'eco'
	assert cfg.chunk_size == 2048 && cfg.prefill_yield_chunks == 4

	config.apply_prefill_profile(mut cfg, 'balanced') or { panic(err) }
	assert cfg.prefill_profile == 'balanced' && cfg.chunk_size == 16384

	mut bad_prof := false
	config.apply_prefill_profile(mut cfg, 'nonexistent_profile') or { bad_prof = true }
	assert bad_prof

	// 2. --demo-tiny defaults validate cleanly.
	mut tiny := config.RuntimeConfig{}
	config.apply_demo_tiny_defaults(mut tiny)
	assert tiny.demo_tiny == true
	assert tiny.served_name == 'esv-demo-tiny'
	assert tiny.max_batch_size == 2 && tiny.max_seq_len == 2048 && !tiny.warmup
	config.validate_config(tiny) or { panic('demo_tiny config must be valid: ${err}') }

	// 3. Pluggable RequestExtension white-label chain.
	mut chain := telemetry.new_request_extension_chain()
	chain.register(TestWhiteLabelExt{ tag: 'acme-policy' })

	mut ok_ctx := telemetry.RequestContext{
		request_id: 'r1'
		path:       '/v1/chat/completions'
		model:      'esv'
		headers:    {}
		metadata:   {}
	}
	assert chain.run_start(mut ok_ctx)
	assert ok_ctx.metadata['ext'] == 'acme-policy'
	chain.run_complete(ok_ctx, 200, 4.2)

	mut blk_ctx := telemetry.RequestContext{
		request_id: 'r2'
		path:       '/v1/chat/completions'
		model:      'esv'
		headers:    {
			'X-Block': '1'
		}
		metadata:   {}
	}
	assert !chain.run_start(mut blk_ctx)
	assert blk_ctx.reject_status == 451
	assert blk_ctx.reject_reason == 'blocked by policy'
}

fn run_bash_script(args []string) (int, string) {
	bash_path := os.find_abs_path_of_executable('bash') or { '/bin/bash' }
	mut proc := os.new_process(bash_path)
	proc.set_args(args)
	// Merge stderr into stdout so the combined output is drained through a single
	// pipe. Slurping stdout then stderr sequentially can deadlock when a child
	// fills the stderr pipe buffer while the parent is blocked reading stdout.
	proc.set_redirect_stdio_merged()
	proc.run()
	out := proc.stdout_slurp()
	proc.wait()
	code := proc.code
	proc.close()
	return code, out
}

fn test_d12_02_e2e_verify_self_test_and_sabotage_proofs() {
	rc, out := run_bash_script(['scripts/e2e_verify.sh', '--self-test'])
	assert rc == 0, 'e2e_verify.sh --self-test failed (rc=${rc}): ${out}'
	assert out.contains('repeat_check GREEN arm')
	assert out.contains('repeat_check RED sabotage arm')
	assert out.contains('overlap_check GREEN arm')
	assert out.contains('overlap_check RED text sabotage arm')
	assert out.contains('overlap_check RED logprob sabotage arm')

	dry_rc, dry_out := run_bash_script(['scripts/e2e_verify.sh', '--dry-run'])
	assert dry_rc == 0, 'e2e_verify.sh --dry-run failed: ${dry_out}'
	assert dry_out.contains('Gate 1:') && dry_out.contains('Gate 6:')
}

fn test_d12_03_zero_unwired_and_static_watchdogs_green() {
	// The whole-repo zero-unwired/dead-code scan is enforced by the compliance
	// lane of fast_verify (`zero_unwired_gate` -> scripts/check_zero_unwired.sh),
	// which runs in the same verify invocation. Running that full repo-wide awk
	// pass a second time inside a unit test costs ~4.5s idle and measured ~25s
	// while fast_verify's parallel compile/compliance load was active, pushing
	// this test file past its 30s timeout (SIGKILL, no test-function hang).
	// Exercise the gate's own fast watchdog self-test here and assert the wiring
	// that guarantees the full scan runs in both make and fast_verify.
	rc, out := run_bash_script(['scripts/check_zero_unwired.sh', '--self-test'])
	assert rc == 0, 'check_zero_unwired.sh --self-test failed (rc=${rc}): ${out}'
	assert out.contains('VERDICT: SELF-TEST GREEN')

	compliance := os.read_file('scripts/check_compliance.sh') or {
		panic('cannot read scripts/check_compliance.sh: ${err}')
	}
	assert compliance.contains('"sib1:zero_unwired_gate:scripts/check_zero_unwired.sh"')
	fv := os.read_file('scripts/fast_verify.sh') or { panic('cannot read scripts/fast_verify.sh: ${err}') }
	assert fv.contains('check_compliance.sh')

	mk := os.read_file('Makefile') or { panic('cannot read Makefile: ${err}') }
	assert mk.contains('./scripts/check_zero_unwired.sh')
	assert mk.contains('./scripts/e2e_verify.sh --self-test')
}

fn feed_chunked(mut p parser.StreamParser, text string, chunk_sz int) []parser.StreamDelta {
	mut out := []parser.StreamDelta{}
	mut i := 0
	for i < text.len {
		end := if i + chunk_sz < text.len { i + chunk_sz } else { text.len }
		out << p.feed(text[i..end])
		i = end
	}
	out << p.flush()
	return out
}

fn test_d12_04_tool_call_drift_corpus_and_vision_security_suite() {
	// 1. Real-world agent tool-call drift corpus (whole + 3-byte chunked splits).
	// Specimen 1: Standard XML tool call
	mut p1 := parser.StreamParser{}
	d1 := feed_chunked(mut p1, '<tool_call><function=search_code><parameter=query>kv_cache</parameter><parameter=limit>10</parameter></function></tool_call>', 3)
	mut calls1 := []parser.ParsedToolCall{}
	for d in d1 {
		if tc := d.tool_call {
			calls1 << tc
		}
	}
	assert calls1.len == 1
	assert calls1[0].name == 'search_code'
	assert (calls1[0].args['query'] or { '' }) == 'kv_cache'
	assert (calls1[0].args['limit'] or { '' }) == '10'

	// Specimen 2: <think> block followed by tool call
	mut p2 := parser.StreamParser{}
	d2 := feed_chunked(mut p2, '<think>Need to check disk.</think><tool_call><function=df_check><parameter=path>/data</parameter></function></tool_call>', 5)
	mut saw_think := false
	mut calls2 := []parser.ParsedToolCall{}
	for d in d2 {
		if d.reasoning.len > 0 {
			saw_think = true
		}
		if tc := d.tool_call {
			calls2 << tc
		}
	}
	assert saw_think
	assert calls2.len == 1 && calls2[0].name == 'df_check'

	// Specimen 3: Multi-tool call in a single turn
	mut p3 := parser.StreamParser{}
	d3 := feed_chunked(mut p3, '<tool_call><function=a><parameter=x>1</parameter></function></tool_call><tool_call><function=b><parameter=y>2</parameter></function></tool_call>', 7)
	mut calls3 := []parser.ParsedToolCall{}
	for d in d3 {
		if tc := d.tool_call {
			calls3 << tc
		}
	}
	assert calls3.len == 2 && calls3[0].name == 'a' && calls3[1].name == 'b'

	// Specimen 4: Nested JSON & schema coercion (bool, int, object, array, double-encoded)
	schema := '{"type":"object","properties":{"count":{"type":"integer"},"enabled":{"type":"boolean"},"tags":{"type":"array","items":{"type":"string"}},"opts":{"type":"object"}}}'
	norm := parser.normalize_tool_args_json({
		'count':   '42'
		'enabled': 'true'
		'tags':    '["a","b"]'
		'opts':    '{"k":"v"}'
	}, schema)
	assert norm.contains('"count":42')
	assert norm.contains('"enabled":true')
	assert norm.contains('"tags":["a","b"]')
	assert norm.contains('"opts":{"k":"v"}')

	// Specimen 5: Streaming incremental ToolCallDelta emission
	mut p5 := parser.new_streaming_tool_parser()
	d5 := feed_chunked(mut p5, '<tool_call><function=write_file><parameter=content>hello world</parameter></function></tool_call>', 4)
	mut saw_delta := false
	for d in d5 {
		if _ := d.tool_call_delta {
			saw_delta = true
		}
	}
	assert saw_delta

	// Specimen 6: Empty XML arguments & UTF-8 CJK/emoji arguments
	mut p6 := parser.StreamParser{}
	d6 := feed_chunked(mut p6, '<tool_call><function=ping></function></tool_call><tool_call><function=echo><parameter=msg>日本語🚀ok</parameter></function></tool_call>', 4)
	mut calls6 := []parser.ParsedToolCall{}
	for d in d6 {
		if tc := d.tool_call {
			calls6 << tc
		}
	}
	assert calls6.len == 2 && calls6[0].name == 'ping' && calls6[1].name == 'echo'
	assert (calls6[1].args['msg'] or { '' }).contains('日本語')

	// Specimen 7: Runaway argument repetition loop detector (positive & negative control)
	loop_str := 'repeat_segment_1234567890_'.repeat(5)
	assert parser.detect_arg_repetition_loop(loop_str) == true
	assert parser.detect_arg_repetition_loop('normal non-repeating tool argument payload with unique tokens 12345') == false

	// 2. Verify validate_vision.sh has all 5 D12-04 security checks and valid bash syntax.
	vis := os.read_file('scripts/bench/validate_vision.sh') or { panic(err) }
	assert vis.contains('file:///etc/passwd')
	assert vis.contains('169.254.169.254')
	assert vis.contains('#EXTM3U')
	assert vis.contains('non-user role visual attachment')
	assert vis.contains('<|esv_media_0|>')
	bn_rc, bn_out := run_bash_script(['-n', 'scripts/bench/validate_vision.sh'])
	assert bn_rc == 0, 'validate_vision.sh syntax error: ${bn_out}'
}

// ---------------------------------------------------------------------------
// Substrate UI, Monitor, and Launcher Proofs
// ---------------------------------------------------------------------------

fn test_web_ui_memory_map_monitor_and_agent_launcher() {
	// 1. Memory Map conservation invariant: non-overlapping regions summing to 1.0
	regions := es_cli.compute_memory_map_layout(96000.0, 42000.0, 28000.0, 4000.0, 2000.0)
	assert regions.len == 5 // weights, kv_cache, activations, overhead, free
	mut total_w := 0.0
	mut prev_end := 0.0
	for r in regions {
		assert math.abs(r.x_norm - prev_end) < 1e-9
		assert r.width_norm > 0.0
		assert !r.overflow
		prev_end = r.x_norm + r.width_norm
		total_w += r.width_norm
	}
	assert math.abs(total_w - 1.0) < 1e-9

	// 2. Adversarial oversubscription: flags overflow=true and normalizes without exceeding 1.0
	over := es_cli.compute_memory_map_layout(24000.0, 20000.0, 10000.0, 2000.0, 1000.0)
	assert over.len == 4 // no free slice
	mut over_sum := 0.0
	for r in over {
		assert r.overflow == true
		over_sum += r.width_norm
	}
	assert math.abs(over_sum - 1.0) < 1e-9
	assert es_cli.compute_memory_map_layout(0.0, 100.0, 100.0, 0.0, 0.0).len == 0

	// 3. API Monitor ring buffer bounded eviction + secret header redaction (sabotage proof)
	mut ring := telemetry.new_api_monitor_ring(2)
	ring.record(telemetry.ApiMonitorRecord{
		request_id: 'r1'
		method:     'POST'
		path:       '/v1/chat/completions'
		status:     200
		latency_ms: 12.5
		tokens:     42
		ts_unix:    1000
		headers:    {
			'Authorization': 'Bearer super-secret-token'
			'X-Api-Key':     'sk-secret-123'
			'Content-Type':  'application/json'
		}
	})
	assert ring.records[0].headers['Authorization'] == '[REDACTED]'
	assert ring.records[0].headers['X-Api-Key'] == '[REDACTED]'
	assert ring.records[0].headers['Content-Type'] == 'application/json'
	ring.record(telemetry.ApiMonitorRecord{ request_id: 'r2', method: 'GET', path: '/health', status: 200 })
	ring.record(telemetry.ApiMonitorRecord{ request_id: 'r3', method: 'GET', path: '/v1/models', status: 200 })
	assert ring.records.len == 2 && ring.dropped == 1
	rj := ring.to_json()
	assert rj.contains('"dropped":1') && !rj.contains('super-secret-token')
	r2_idx := rj.index('"id":"r2"') or { -1 }
	r3_idx := rj.index('"id":"r3"') or { -1 }
	assert r2_idx >= 0 && r3_idx > r2_idx && !rj.contains('"id":"r1"')
	ring.record(telemetry.ApiMonitorRecord{ request_id: 'r4', method: 'GET', path: '/metrics', status: 200 })
	assert ring.records.len == 2 && ring.dropped == 2
	rj2 := ring.to_json()
	assert rj2.contains('"dropped":2')
	r3_idx2 := rj2.index('"id":"r3"') or { -1 }
	r4_idx2 := rj2.index('"id":"r4"') or { -1 }
	assert r3_idx2 >= 0 && r4_idx2 > r3_idx2 && !rj2.contains('"id":"r2"') && !rj2.contains('"id":"r1"')

	// 4. i18n fallback + Playground/Tauri manifest + Agent launcher injection sabotage guard
	assert es_cli.i18n_lookup('es', 'ui.memmap') == 'Mapa de Memoria'
	assert es_cli.i18n_lookup('zz', 'ui.memmap') == 'Memory Map'
	assert es_cli.i18n_lookup('en', 'ui.missing_key') == 'ui.missing_key'
	cfg := es_cli.UiBundleConfig{ locale: 'de', served_model: 'qwen4-35b' }
	assert es_cli.render_playground_manifest(cfg).contains('"offline_katex":true')
	assert es_cli.render_tauri_desktop_config(cfg).contains('Engine Synthesis Spielplatz')
	env_ok := es_cli.build_agent_launch_env('claude', 'http://127.0.0.1:8888', 'qwen4-35b', 'tok123') or { panic(err) }
	assert env_ok['ANTHROPIC_BASE_URL'] == 'http://127.0.0.1:8888'
	mut rejected_inj := false
	_ = es_cli.build_agent_launch_env('codex', 'http://127.0.0.1:8888\nEVIL=1', 'm', 'k') or {
		rejected_inj = true
		map[string]string{}
	}
	assert rejected_inj
	mut rejected_scheme := false
	_ = es_cli.build_agent_launch_env('codex', 'file:///etc/passwd', 'm', 'k') or {
		rejected_scheme = true
		map[string]string{}
	}
	assert rejected_scheme
}

fn test_d10_04_tui_sparkline_sixel_dashboard_and_keys() {
	// 1. ANSI sparkline monotonic invariant & NaN/Inf resilience
	sp := es_cli.render_ansi_sparkline([10.0, 20.0, 30.0, 40.0, 50.0], 5)
	assert sp == '▁▃▅▆█'
	assert es_cli.render_ansi_sparkline([], 8) == ''
	sp_nan := es_cli.render_ansi_sparkline([math.nan(), 5.0, 5.0], 3)
	assert sp_nan.len > 0

	// 2. 24-bit DEC Sixel DCS bar framing & clamping invariant
	sx := es_cli.render_sixel_bar(50.0, 100, 12)
	assert sx.starts_with('\x1bPq#0;2;') && sx.ends_with('\x1b\\')
	assert sx.contains('#1!50~#0!50~')
	sx_clamp := es_cli.render_sixel_bar(250.0, 40, 6)
	assert sx_clamp.contains('#1!40~') && !sx_clamp.contains('#0!0~')

	// 3. Full dashboard render respects row limit & sixel toggle
	snap := es_cli.TuiMetricsSnapshot{
		model_name:     'qwen4-35b'
		tps:            112.4
		ttft_ms:        45.2
		itl_ms:         8.9
		vram_used_gib:  48.0
		vram_total_gib: 96.0
		gpu_temp_c:     64
		gpu_power_w:    285.0
		active_reqs:    3
		kv_util_pct:    42.0
		history_tps:    [90.0, 100.0, 112.4]
	}
	dash_ascii := es_cli.render_tui_dashboard(snap, 80, 10, false)
	assert dash_ascii.contains('112.4 tok/s') && dash_ascii.contains('KV-Gauge: [')
	dash_sixel := es_cli.render_tui_dashboard(snap, 80, 10, true)
	assert dash_sixel.contains('\x1bPq')
	dash_short := es_cli.render_tui_dashboard(snap, 80, 2, false)
	assert dash_short.split_into_lines().len == 2

	// 4. Key decoder covering Ctrl+C, q, CSI arrows, Shift+Tab
	assert es_cli.decode_tui_key([u8(3)]) == .quit
	assert es_cli.decode_tui_key([u8(`q`)]) == .quit
	assert es_cli.decode_tui_key([u8(0x1b), u8(`[`), u8(`A`)]) == .scroll_up
	assert es_cli.decode_tui_key([u8(0x1b), u8(`[`), u8(`Z`)]) == .prev_tab
	assert es_cli.decode_tui_key([]) == .none_action
}

fn test_d10_05_telemetry_hub_otlp_power_experts_stacks_and_usage() {
	// 1. Multi-node hub ingest, replay & alert cooldown deduplication
	rules := [
		telemetry.AlertRule{ name: 'hot_gpu', metric: 'gpu_temp_c', threshold: 80.0, cooldown_s: 60, severity: 'critical' },
	]
	mut hub := telemetry.new_telemetry_hub(16, rules)
	ev1 := hub.ingest(telemetry.NodeTelemetrySample{ node_id: 'n1', ts_unix: 1000, tps: 90.0, gpu_temp_c: 85 })
	assert ev1.len == 1 && ev1[0].rule_name == 'hot_gpu'
	// Within cooldown (1030 - 1000 < 60): must NOT re-fire
	ev2 := hub.ingest(telemetry.NodeTelemetrySample{ node_id: 'n1', ts_unix: 1030, tps: 88.0, gpu_temp_c: 86 })
	assert ev2.len == 0
	// After cooldown (1065 - 1000 >= 60): fires again
	ev3 := hub.ingest(telemetry.NodeTelemetrySample{ node_id: 'n1', ts_unix: 1065, tps: 85.0, gpu_temp_c: 87 })
	assert ev3.len == 1
	assert hub.replay_node('n1', 1020).len == 2

	// 2. OTLP JSON validation (GREEN + sabotaged all-zero trace_id RED)
	otlp_ok := telemetry.format_otlp_json_batch([
		telemetry.OtlpSpan{
			trace_id:      '4bf92f3577b34da6a3ce929d0e0e4736'
			span_id:       '00f067aa0ba902b7'
			name:          'decode_step'
			start_unix_ns: 1000
			end_unix_ns:   2500
		},
	], 'engine-synthesis') or { panic(err) }
	assert otlp_ok.contains('"resourceSpans"') && otlp_ok.contains('decode_step')
	mut bad_otlp := false
	_ = telemetry.format_otlp_json_batch([
		telemetry.OtlpSpan{
			trace_id:      '00000000000000000000000000000000'
			span_id:       '00f067aa0ba902b7'
			name:          'bad'
			start_unix_ns: 1000
			end_unix_ns:   2000
		},
	], 'svc') or {
		bad_otlp = true
		''
	}
	assert bad_otlp

	// 3. Power efficiency (RAPL + NVML) mathematical identity: joules_per_tok * tok_per_watt == 1.0
	pwr := telemetry.compute_power_efficiency(telemetry.PowerSample{
		nvml_gpu_watts:  300.0
		rapl_pkg_watts:  80.0
		rapl_dram_watts: 20.0
	}, 100.0)
	assert math.abs(pwr.total_watts - 400.0) < 1e-9
	assert math.abs(pwr.joules_per_tok - 4.0) < 1e-9
	assert math.abs(pwr.joules_per_tok * pwr.tok_per_watt - 1.0) < 1e-9

	// 4. Expert heatmap entropy & imbalance mathematical bounds
	mut hm := telemetry.new_expert_heatmap(2, 4)
	// Uniform layer 0: imbalance == 1.0, normalized entropy == 1.0
	for e := 0; e < 4; e++ {
		assert hm.record_route(0, e, 25)
	}
	assert math.abs(hm.layer_imbalance_ratio(0) - 1.0) < 1e-9
	assert math.abs(hm.layer_entropy_norm(0) - 1.0) < 1e-9
	// Collapsed layer 1 (all hits on expert 0): imbalance == 4.0, entropy == 0.0
	assert hm.record_route(1, 0, 100)
	assert math.abs(hm.layer_imbalance_ratio(1) - 4.0) < 1e-9
	assert math.abs(hm.layer_entropy_norm(1) - 0.0) < 1e-9
	assert !hm.record_route(99, 0, 1)

	// 5. Stack sampler folding + atomic usage.json roundtrip + Grafana JSON
	folded := telemetry.fold_stack_samples([
		telemetry.StackFrameSample{ frames: ['main', 'step_batch', 'moe_gemm'], weight: 3 },
		telemetry.StackFrameSample{ frames: ['main', 'step_batch', 'moe_gemm'], weight: 2 },
	])
	assert folded['main;step_batch;moe_gemm'] == 5
	upath := '/tmp/esv_test_usage_${os.getpid()}.json'
	defer { os.rm(upath) or {} }
	telemetry.persist_usage_json(upath, telemetry.UsageLedger{
		prompt_tokens:     1234
		completion_tokens: 567
		cached_tokens:     890
		requests:          12
		uptime_s:          3600
	}) or { panic(err) }
	loaded := telemetry.load_usage_json(upath) or { panic(err) }
	assert loaded.prompt_tokens == 1234 && loaded.completion_tokens == 567 && loaded.requests == 12
	assert telemetry.generate_grafana_dashboard_json('esv').contains('es_decode_tps')
}

fn test_d10_06_hardware_fit_autotune_and_operator_doctor() {
	spec := telemetry.ModelFitSpec{
		name:            'qwen4-35b-a3b'
		params_b:        35.0
		active_params_b: 3.0
		quant_bits:      4.25
		num_layers:      40
		kv_heads:        4
		head_dim:        256
		context_len:     32768
		batch_size:      2
	}
	// 1. 96 GiB Blackwell fits comfortably with high estimated TPS
	fit96 := telemetry.predict_hardware_fit(spec, 95.6, 1792.0, 2.0)
	assert fit96.fits && fit96.verdict == 'FIT_OK'
	assert fit96.headroom_gib > 50.0
	assert fit96.est_decode_tps > 500.0

	// 2. Sabotage/adversarial: 16 GiB GPU cannot fit 35B Q4 weights -> OOM_RISK
	fit16 := telemetry.predict_hardware_fit(spec, 16.0, 716.0, 1.0)
	assert !fit16.fits && fit16.verdict == 'OOM_RISK'
	assert fit16.max_safe_context == 0

	// 3. Monotonicity invariant: increasing batch_size strictly reduces headroom
	spec_b4 := telemetry.ModelFitSpec{
		...spec
		batch_size: 4
	}
	fit96_b4 := telemetry.predict_hardware_fit(spec_b4, 95.6, 1792.0, 2.0)
	assert fit96_b4.kv_cache_gib > fit96.kv_cache_gib
	assert fit96_b4.headroom_gib < fit96.headroom_gib

	// 4. Autotune adapts profile & batch to hardware
	caps_big := telemetry.HostCapabilities{ gpu_name: 'RTX PRO 6000', compute_cap: '12.0', vram_gib: 95.6, host_ram_gib: 128.0 }
	rec := telemetry.autotune_runtime_knobs(spec, caps_big, 1792.0)
	assert rec.kv_codec == 'nvfp4' && rec.profile == 'throughput' && rec.max_batch_size == 8

	// 5. Operator doctor GREEN vs RED sabotage (invalid port + missing model_dir)
	doc_ok := telemetry.run_operator_doctor(caps_big, '', 8888)
	assert doc_ok.overall_ok
	assert telemetry.format_doctor_report(doc_ok).contains('verdict=GREEN')
	doc_bad := telemetry.run_operator_doctor(telemetry.HostCapabilities{ vram_gib: 4.0 }, '/nonexistent/esv/dir', 99999)
	assert !doc_bad.overall_ok
	assert telemetry.format_doctor_report(doc_bad).contains('verdict=RED')
}

fn test_d11_06_enterprise_auth_cidr_hmac_ratelimit_tls_spake2_ssh() {
	// 1. Hot-reloaded SHA-256 http-token + separate METRICS_TOKEN
	mut store := security.new_hot_token_store('initial-http-tok', 'separate-metrics-tok')
	assert store.verify_http_token('initial-http-tok')
	assert !store.verify_http_token('separate-metrics-tok')
	assert store.verify_metrics_token('separate-metrics-tok')
	assert !store.verify_metrics_token('initial-http-tok')
	tok_file := '/tmp/esv_hot_tok_${os.getpid()}.txt'
	defer { os.rm(tok_file) or {} }
	os.write_file(tok_file, 'rotated-http-tok\n') or { panic(err) }
	store.reload_http_token_from_file(tok_file) or { panic(err) }
	assert store.reload_count == 1
	assert !store.verify_http_token('initial-http-tok')
	assert store.verify_http_token('rotated-http-tok')

	// 2. IPv4 CIDR allowlist (RFC 5737 TEST-NET + RFC 1918 10/8) + malformed IP rejection
	rules := security.parse_cidr_list('10.0.0.0/8, 203.0.113.0/24') or { panic(err) }
	assert security.cidr_allows_ip(rules, '10.42.1.7')
	assert security.cidr_allows_ip(rules, '203.0.113.55')
	assert !security.cidr_allows_ip(rules, '198.51.100.1')
	assert !security.cidr_allows_ip(rules, '999.0.0.1')
	mut bad_cidr := false
	_ = security.parse_cidr('10.0.0.0/33') or {
		bad_cidr = true
		security.CidrRule{}
	}
	assert bad_cidr

	// 3. HMAC dashboard cookie: valid, tampered (sabotage), and expired
	signer := security.HmacCookieSigner{ secret: '0123456789abcdef-hmac-key' }
	cookie := signer.sign_session('admin', 2000) or { panic(err) }
	assert signer.verify_session(cookie, 1500)
	assert !signer.verify_session(cookie, 2500) // expired
	tampered := 'root' + cookie[5..]
	assert !signer.verify_session(tampered, 1500)

	// 4. Sliding-window 5/min login rate limiter
	mut rl := security.new_login_rate_limiter(5, 60)
	for i := 0; i < 5; i++ {
		assert rl.allow_attempt('203.0.113.9', 1000 + i)
	}
	assert !rl.allow_attempt('203.0.113.9', 1010) // 6th attempt within 60s blocked
	assert rl.allow_attempt('203.0.113.9', 1061) // after window slides, allowed

	// 5. TLS validator: half-configured cert/key rejected
	security.validate_tls_config(security.TlsConfig{ cert_path: '/etc/esv/cert.pem', key_path: '/etc/esv/key.pem', min_version: '1.3' }) or { panic(err) }
	mut bad_tls := false
	security.validate_tls_config(security.TlsConfig{ cert_path: '/etc/esv/cert.pem', key_path: '' }) or { bad_tls = true }
	assert bad_tls

	// 6. SPAKE2 LAN pairing + mDNS + SSH remote control plane injection guard
	srv_pair := security.Spake2PairingSession{
		pin_code:     '482913'
		client_nonce: 'client-nonce-001'
		server_nonce: 'server-nonce-002'
		service_name: 'esv-node-a'
		port:         8888
		role:         .server
	}
	cli_pair := security.Spake2PairingSession{
		pin_code:     '482913'
		client_nonce: 'client-nonce-001'
		server_nonce: 'server-nonce-002'
		service_name: 'esv-node-a'
		port:         8888
		role:         .client
	}
	srv_commit := srv_pair.transcript_commitment() or { panic(err) }
	cli_commit := cli_pair.transcript_commitment() or { panic(err) }
	assert !srv_pair.verify_peer_commitment(srv_commit)
	assert !cli_pair.verify_peer_commitment(cli_commit)
	assert srv_pair.verify_peer_commitment(cli_commit)
	assert cli_pair.verify_peer_commitment(srv_commit)
	assert !srv_pair.verify_peer_commitment('0'.repeat(64))
	assert srv_pair.mdns_service_record().contains('._esv._tcp.local.')

	ssh_args := security.build_engine_ctl_ssh_args('node-a.example.org', 'esvops', 2222, .drain) or { panic(err) }
	assert ssh_args.contains('BatchMode=yes') && ssh_args.last() == 'drain'
	mut bad_ssh := false
	_ = security.build_engine_ctl_ssh_args('node-a;rm -rf /', 'esvops', 22, .status) or {
		bad_ssh = true
		[]string{}
	}
	assert bad_ssh
}

fn test_d11_07_packaging_lifeline_signed_update_and_build_gates() {
	// 1. Hardened systemd, Dockerfile, Nix Flake, AppArmor generators
	unit := es_cli.render_systemd_unit(es_cli.SystemdUnitConfig{})
	assert unit.contains('NoNewPrivileges=yes') && unit.contains('ProtectSystem=strict')
	df := es_cli.render_dockerfile('', 'sm_120')
	assert df.contains('ENTRYPOINT ["/usr/local/bin/engine-synthesis"]')
	flake := es_cli.render_nix_flake('2.1.0')
	assert flake.contains('version = "2.1.0"')
	aa := es_cli.render_apparmor_profile('/usr/local/bin/engine-synthesis', '/var/lib/engine-synthesis')
	assert aa.contains('deny /etc/shadow r,')

	// 2. Parent-loss lifeline watchdog + keep-awake guard
	mut life := es_cli.new_lifeline_watchdog(4242)
	assert life.check_parent_alive(4242) && !life.tripped
	assert !life.check_parent_alive(1) && life.tripped
	mut ka := es_cli.KeepAwakeGuard{}
	ka.acquire('serving')
	assert ka.active && ka.acquire_cnt == 1
	ka.release()
	assert !ka.active

	// 3. Signed self-updater: valid upgrade PASSES, downgrade & tampered payload FAIL (sabotage)
	secret := 'release-signing-secret-0123456789'
	payload := 'engine-synthesis-v2.2.0-binary'.bytes()
	digest := sha256.sum(payload).hex()
	sig := hmac.new(secret.bytes(), '2.2.0|${digest}'.bytes(), sha256.sum, sha256.block_size).hex()
	ok := es_cli.verify_signed_update(es_cli.UpdateManifest{
		version:         '2.2.0'
		current_version: '2.1.0'
		sha256_hex:      digest
		signature_hex:   sig
	}, payload, secret) or { panic(err) }
	assert ok

	// Anti-downgrade sabotage
	mut downgrade_blocked := false
	_ = es_cli.verify_signed_update(es_cli.UpdateManifest{
		version:         '2.0.9'
		current_version: '2.1.0'
		sha256_hex:      digest
		signature_hex:   sig
	}, payload, secret) or {
		downgrade_blocked = true
		false
	}
	assert downgrade_blocked

	// Tampered payload sabotage
	mut tamper_blocked := false
	_ = es_cli.verify_signed_update(es_cli.UpdateManifest{
		version:         '2.2.0'
		current_version: '2.1.0'
		sha256_hex:      digest
		signature_hex:   sig
	}, 'tampered-binary'.bytes(), secret) or {
		tamper_blocked = true
		false
	}
	assert tamper_blocked

	// 4. Build/portability gates: GREEN vs 4 RED violations
	g_ok := es_cli.evaluate_build_gates(0, 0, 34, 16384)
	assert g_ok.passed && g_ok.violations.len == 0
	g_bad := es_cli.evaluate_build_gates(2, 5, 38, 131072)
	assert !g_bad.passed && g_bad.violations.len == 4
}

fn test_lane_2a_http_handler_security_headers_and_nonce_routes() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv_core.new_page_table(16, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	defer {
		h.close_resources()
	}

	// 1. Mutating request with X-ESV-Nonce and missing/whitespace X-ESV-Timestamp -> 400.
	mut hdr_missing := nhttp.new_header()
	hdr_missing.add_custom('X-ESV-Nonce', 'nonce-missing-ts-001') or { panic(err) }
	resp_missing := h.handle(nhttp.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: hdr_missing
		data:   '{}'
	})
	assert resp_missing.status_code == 400
	assert resp_missing.body.contains('missing_nonce_timestamp')

	mut hdr_ws := nhttp.new_header()
	hdr_ws.add_custom('X-ESV-Nonce', 'nonce-ws-ts-002') or { panic(err) }
	hdr_ws.add_custom('X-ESV-Timestamp', '   ') or { panic(err) }
	resp_ws := h.handle(nhttp.Request{
		method: .post
		url:    '/v1/chat/completions'
		header: hdr_ws
		data:   '{}'
	})
	assert resp_ws.status_code == 400
	assert resp_ws.body.contains('missing_nonce_timestamp')

	// 2. OPTIONS preflight returns mandatory security headers.
	resp_opt := h.handle(nhttp.Request{
		method: .options
		url:    '/v1/chat/completions'
	})
	assert (resp_opt.header.get(.x_content_type_options) or { '' }) == 'nosniff'
	assert (resp_opt.header.get(.x_frame_options) or { '' }) == 'DENY'
	assert (resp_opt.header.get(.content_security_policy) or { '' }).len > 0

	// 3. GET /admin returns no-cache directive and deterministic non-empty CSP header.
	resp_adm1 := h.handle(nhttp.Request{
		method: .get
		url:    '/admin'
	})
	assert resp_adm1.status_code == 200
	assert (resp_adm1.header.get(.cache_control) or { '' }) == 'no-cache, no-store, must-revalidate'
	csp1 := resp_adm1.header.get(.content_security_policy) or { '' }
	assert csp1.contains("default-src 'self'")
	resp_adm2 := h.handle(nhttp.Request{
		method: .get
		url:    '/admin'
	})
	assert resp_adm2.status_code == 200
	assert (resp_adm2.header.get(.content_security_policy) or { '' }) == csp1

	// 4. Non-GET on /v1/telemetry returns 405 with Allow: GET.
	resp_tel_405 := h.handle(nhttp.Request{
		method: .post
		url:    '/v1/telemetry'
	})
	assert resp_tel_405.status_code == 405
	assert (resp_tel_405.header.get(.allow) or { '' }) == 'GET'
}
