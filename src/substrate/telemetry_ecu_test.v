// Scope: Substrate NVML desktop gate, SHM telemetry, adaptive ECU thresholds, and parallel BPE parity.
// Targets: thermal thresholds, expert heat/entropy, coverage watchdog, draft prefix, and generation config.
// Invariants: bit-for-bit parity between parallel and serial BPE and safe NVML desktop gating.
module substrate

import config
import kv
import math
import net.http
import os
import server
import strings
import tokenizer

fn test_nvml_desktop_safe_gate() {
	prev_dis := os.getenv('ESV_DISABLE_NVML')
	prev_en := os.getenv('ESV_ENABLE_NVML')
	defer {
		if prev_dis.len > 0 {
			os.setenv('ESV_DISABLE_NVML', prev_dis, true)
		} else {
			os.unsetenv('ESV_DISABLE_NVML')
		}
		if prev_en.len > 0 {
			os.setenv('ESV_ENABLE_NVML', prev_en, true)
		} else {
			os.unsetenv('ESV_ENABLE_NVML')
		}
	}
	os.setenv('ESV_DISABLE_NVML', '1', true)
	os.setenv('ESV_ENABLE_NVML', '1', true)
	assert !nvml_allowed()
	mut probe := NvmlProbe{}
	sample := probe.sample()
	assert !sample.available
	assert sample.gated_reason == 'disabled_by_env'
	js := sample.to_json()
	assert js.contains('"available":false')
}

fn test_shm_telemetry_roundtrip() {
	assert os.is_dir('/dev/shm'), '/dev/shm must exist on Linux for SHM telemetry test'
	orig_xdg := os.getenv('XDG_RUNTIME_DIR')
	defer {
		if orig_xdg.len > 0 {
			os.setenv('XDG_RUNTIME_DIR', orig_xdg, true)
		} else {
			os.unsetenv('XDG_RUNTIME_DIR')
		}
	}
	// Isolate from a host XDG_RUNTIME_DIR (which may be full on live hosts) so
	// this test exercises the /dev/shm path it asserts above.
	os.unsetenv('XDG_RUNTIME_DIR')
	port := 50000 + (os.getpid() % 10000)
	path := shm_telemetry_path(port)
	defer {
		os.rm(path) or {}
	}
	payload := '{"status":"ok","decode_tps":123.4,"active_jobs":2}'
	written := write_shm_telemetry(port, payload) or { panic('write_shm_telemetry failed: ${err}') }
	assert written == path
	assert os.file_size(path) == u64(shm_telemetry_size)
	read_back := read_shm_telemetry(port) or { panic('read_shm_telemetry failed: ${err}') }
	assert read_back == payload
}

fn test_adaptive_ecu_thermal_thresholds() {
	assert parse_power_mode('full') == .full
	assert parse_power_mode('auto') == .auto_mode
	assert parse_power_mode('eco') == .eco

	// Full mode never throttles
	mut ecu_full := AdaptiveEcu{
		mode: .full
	}
	a_full := ecu_full.evaluate(88, 8, true)
	assert a_full.throttle_level == 0
	assert a_full.chunk_size_scale == 1.0
	assert !a_full.inter_step_yield

	// Auto mode: <=75 nominal, >75 warm smooth, >82 hot throttle
	mut ecu_auto := AdaptiveEcu{
		mode: .auto_mode
	}
	a_nom := ecu_auto.evaluate(75, 8, true)
	assert a_nom.throttle_level == 0
	assert a_nom.chunk_size_scale == 1.0
	a_warm := ecu_auto.evaluate(78, 8, true)
	assert a_warm.throttle_level == 1
	assert a_warm.chunk_size_scale < 1.0
	assert a_warm.inter_step_yield
	a_hot := ecu_auto.evaluate(85, 8, false)
	assert a_hot.throttle_level == 2
	assert a_hot.target_max_batch == 4
	assert a_hot.inter_step_yield
	assert ecu_auto.throttled_steps == 2

	// Eco mode: <=65 nominal, >65 warm smooth, >74 hot throttle
	mut ecu_eco := AdaptiveEcu{
		mode: .eco
	}
	e_nom := ecu_eco.evaluate(65, 6, true)
	assert e_nom.throttle_level == 0
	e_warm := ecu_eco.evaluate(68, 6, true)
	assert e_warm.throttle_level == 1
	assert e_warm.chunk_size_scale < 0.75
	e_hot := ecu_eco.evaluate(76, 6, false)
	assert e_hot.throttle_level == 2
	assert e_hot.target_max_batch == 3
}

fn test_expert_heat_tracker_and_entropy() {
	mut tr := new_expert_heat_tracker(2, 4)
	// Layer 0: perfectly uniform across 4 experts -> entropy == 1.0
	tr.record_route(0, [0, 1, 2, 3])
	assert math.abs(tr.layer_entropy(0) - 1.0) < 1e-6
	// Layer 1: single expert concentrated -> entropy == 0.0
	tr.record_route(1, [2, 2, 2, 2])
	assert math.abs(tr.layer_entropy(1)) < 1e-6
	assert tr.total_routes == 8
	top := tr.top_experts(2)
	assert top.len == 2
	assert top[0].expert_id == 2
	assert top[0].hits == 5
	js := tr.to_json(4)
	assert js.contains('"total_routes":8')
	assert js.contains('"top_experts":[')
	assert js.contains('"layer_entropy":[1.0000,0.0000]')
}

fn test_kernel_coverage_watchdog() {
	mut wd := KernelCoverageWatchdog{}
	assert wd.status() == 'ok'
	wd.record_graph_hit()
	wd.record_graph_hit()
	wd.record_graph_miss()
	wd.record_vision_call()
	wd.record_disk_restore()
	assert wd.status() == 'ok'
	js_ok := wd.to_json()
	assert js_ok.contains('"status":"ok"')
	assert js_ok.contains('"graph_hits":2')
	assert js_ok.contains('"vision_calls":1')
	assert js_ok.contains('"disk_restores":1')

	// Eager fallbacks exceeding graph hits -> warn
	wd.record_eager_fallback()
	wd.record_eager_fallback()
	wd.record_eager_fallback()
	assert wd.status() == 'warn'

	// Faulted job -> warn
	mut wd2 := KernelCoverageWatchdog{}
	wd2.record_graph_hit()
	wd2.record_faulted_job()
	assert wd2.status() == 'warn'
	assert wd2.to_json().contains('"status":"warn"')
}

fn test_stable_draft_prefix_and_ws_prefill_and_mcp() {
	// stable_draft_prefix holds back partial trailing word
	assert server.stable_draft_prefix('') == ''
	assert server.stable_draft_prefix('partial') == ''
	assert server.stable_draft_prefix('hello wor') == 'hello '
	assert server.stable_draft_prefix('hello world ') == 'hello world '
	assert server.stable_draft_prefix('line1\nline2') == 'line1\n'
	assert server.stable_draft_prefix('foo(bar') == 'foo('

	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{})

	// ws_prefill message handler
	ws_res := server.handle_ws_prefill_message(mut h, '{"text":"hello world par","cached_prefix_tokens":0}')
	assert ws_res.contains('"stable_len":12')
	assert ws_res.contains('"tokens":')
	assert ws_res.contains('"cached_prefix_tokens":')

	// MCP initialize
	r_init := h.handle_mcp(http.Request{
		method: .post
		url:    '/mcp'
		data:   '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{}}'
	})
	assert r_init.status_code == 200
	assert r_init.body.contains('"engine-synthesis-v"')
	assert r_init.body.contains('"tools"')

	// MCP tools/list
	r_list := h.handle_mcp(http.Request{
		method: .post
		url:    '/mcp'
		data:   '{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}'
	})
	assert r_list.status_code == 200
	for tool in ['esv_status', 'esv_telemetry', 'esv_knobs_get', 'esv_knobs_set', 'esv_benchmark',
		'esv_prewarm'] {
		assert r_list.body.contains('"${tool}"')
	}

	// MCP tools/call: esv_status, esv_telemetry, esv_knobs_get, esv_knobs_set, esv_benchmark, esv_prewarm
	for tool in ['esv_status', 'esv_telemetry', 'esv_knobs_get', 'esv_benchmark'] {
		rc := h.handle_mcp(http.Request{
			method: .post
			url:    '/mcp'
			data:   '{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"${tool}","arguments":{}}}'
		})
		assert rc.status_code == 200
		assert rc.body.contains('"isError":false')
	}
	r_set := h.handle_mcp(http.Request{
		method: .post
		url:    '/mcp'
		data:   '{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"esv_knobs_set","arguments":{"knobs":{"chunk_size":512}}}}'
	})
	assert r_set.status_code == 200
	assert r_set.body.contains('"isError":false')
	assert cs.snapshot().chunk_size == 512

	r_pre := h.handle_mcp(http.Request{
		method: .post
		url:    '/mcp'
		data:   '{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"esv_prewarm","arguments":{"prompt":"hello world"}}}'
	})
	assert r_pre.status_code == 200
	assert r_pre.body.contains('"isError":false')
}

fn test_parallel_bpe_matches_serial_bit_for_bit() {
	b2r, _ := tokenizer.build_byte_unicode()
	mut vocab := map[string]u32{}
	mut next_id := u32(0)
	for b := 0; b < 256; b++ {
		r := b2r[u8(b)] or { rune(b) }
		vocab[r.str()] = next_id
		next_id++
	}
	g := b2r[u8(` `)] or { rune(` `) }
	for tok_s in ['th', 'the', '${g.str()}the', 'in', 'ing', 'er', 're', 'on', 'an', 'ed'] {
		vocab[tok_s] = next_id
		next_id++
	}
	merges := ['t h', 'th e', '${g.str()} the', 'i n', 'in g', 'e r', 'r e', 'o n', 'a n', 'e d']
	mut tok := tokenizer.new_bpe_tokenizer(vocab, merges, map[string]u32{})

	mut sb := strings.new_builder(12000)
	for i := 0; i < 200; i++ {
		sb.write_string("The engine's parallel tokenizer splits line ${i} cleanly on spaces, punctuation! Running 12345 tests.\n")
	}
	big_text := sb.str()
	assert big_text.len >= 4096

	serial_ids := tok.encode_plain_serial(big_text)
	par_ro_ids := tok.encode_readonly(big_text)
	par_mut_ids := tok.encode(big_text)
	assert par_ro_ids == serial_ids
	assert par_mut_ids == serial_ids
	assert tok.decode(par_ro_ids) == big_text
}

fn test_load_generation_config() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_gen_cfg_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	// Missing file returns sentinel defaults
	def_missing := tokenizer.load_generation_config(tmp_dir)
	assert def_missing.temperature < 0.0
	assert def_missing.top_p < 0.0
	assert def_missing.top_k == -1
	assert def_missing.eos_token_ids.len == 0

	// Array eos_token_id + sampling defaults
	cfg_path := os.join_path(tmp_dir, 'generation_config.json')
	os.write_file(cfg_path, '{"temperature":0.7,"top_p":0.9,"top_k":40,"repetition_penalty":1.05,"eos_token_id":[151645,151643]}') or {
		panic(err)
	}
	cfg := tokenizer.load_generation_config(tmp_dir)
	assert math.abs(f64(cfg.temperature) - 0.7) < 1e-4
	assert math.abs(f64(cfg.top_p) - 0.9) < 1e-4
	assert cfg.top_k == 40
	assert math.abs(f64(cfg.repetition_penalty) - 1.05) < 1e-4
	assert cfg.eos_token_ids == [u32(151645), u32(151643)]

	// Scalar eos_token_id
	os.write_file(cfg_path, '{"temperature":0.0,"eos_token_id":151645}') or { panic(err) }
	cfg2 := tokenizer.load_generation_config(tmp_dir)
	assert cfg2.temperature == 0.0
	assert cfg2.eos_token_ids == [u32(151645)]
}

fn test_shm_telemetry_dir_env_and_fallback() {
	orig := os.getenv('XDG_RUNTIME_DIR')
	defer {
		if orig.len > 0 {
			os.setenv('XDG_RUNTIME_DIR', orig, true)
		} else {
			os.unsetenv('XDG_RUNTIME_DIR')
		}
	}
	tmp_dir := os.join_path(os.temp_dir(), 'esv_shm_dir_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	os.setenv('XDG_RUNTIME_DIR', tmp_dir, true)
	assert shm_telemetry_dir() == os.join_path(tmp_dir, 'engine-synthesis-shm')

	os.setenv('XDG_RUNTIME_DIR', 'relative/path', true)
	assert shm_telemetry_dir().starts_with('/dev/shm/esv-')

	os.unsetenv('XDG_RUNTIME_DIR')
	assert shm_telemetry_dir().starts_with('/dev/shm/esv-')
}
