// Behavioral unit tests for CLI entry dispatch and runtime modes in src/main*.v:
// covers run_main_with_args, run_kld_mode, run_serve_mode (ephemeral loopback
// port with pre-requested shutdown), run_boot_warmup, run_inspect_mode, and
// run_abliterate_mode including fail-closed validation on missing/invalid inputs.
module main

import config
import cuda
import loader.runtime
import model.qwen4
import os
import server.http as srv_http
import server.security
import sys.telemetry
import sync.stdatomic

fn test_run_inspect_mode_validation_and_pack_files() {
	// Empty model_dir fails closed.
	mut empty_ok := false
	run_inspect_mode(&config.RuntimeConfig{}) or {
		assert err.msg().contains('--inspect requires --model-dir')
		empty_ok = true
	}
	assert empty_ok

	// Missing path fails closed.
	tmp_dir := config.create_private_temp_dir('es_main_inspect_test') or {
		panic('create_private_temp_dir failed: ${err}')
	}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	missing_path := os.join_path(tmp_dir, 'does_not_exist')
	mut missing_ok := false
	run_inspect_mode(&config.RuntimeConfig{ model_dir: missing_path }) or {
		assert err.msg().contains('does not exist')
		missing_ok = true
	}
	assert missing_ok

	// Unsupported single file fails closed.
	txt_path := os.join_path(tmp_dir, 'notes.txt')
	os.write_file(txt_path, 'not a model container') or { panic(err) }
	mut unsupported_ok := false
	run_inspect_mode(&config.RuntimeConfig{ model_dir: txt_path }) or {
		assert err.msg().contains('unsupported --inspect file type')
		unsupported_ok = true
	}
	assert unsupported_ok

	// Empty directory fails closed.
	empty_dir := os.join_path(tmp_dir, 'empty_sub')
	os.mkdir_all(empty_dir) or { panic(err) }
	mut empty_dir_ok := false
	run_inspect_mode(&config.RuntimeConfig{ model_dir: empty_dir }) or {
		assert err.msg().contains('no config.json')
		empty_dir_ok = true
	}
	assert empty_dir_ok

	// Valid .espack file inspects cleanly (header + CRC32C re-encode + codec sample).
	pack_dir := os.join_path(tmp_dir, 'packs')
	os.mkdir_all(pack_dir) or { panic(err) }
	mut espack_bytes := runtime.encode_espack_header(runtime.EspackHeader{
		version:       1
		arch:          'qwen3'
		quant:         .q4_k
		tensor_count:  2
		payload_bytes: 64
	})
	for i := 0; i < 64; i++ {
		espack_bytes << u8(i)
	}
	espack_path := os.join_path(pack_dir, 'sample.espack')
	os.write_file_array(espack_path, espack_bytes) or { panic(err) }
	run_inspect_mode(&config.RuntimeConfig{ model_dir: espack_path }) or {
		panic('run_inspect_mode(.espack) failed: ${err}')
	}

	// Valid minimal .gguf file inspects cleanly.
	mut gguf_bytes := runtime.encode_gguf_minimal('qwen3', []runtime.GgufTensorInfo{}, 0, 1)
	for i := 0; i < 64; i++ {
		gguf_bytes << u8(i & 0x7f)
	}
	gguf_path := os.join_path(pack_dir, 'sample.gguf')
	os.write_file_array(gguf_path, gguf_bytes) or { panic(err) }
	run_inspect_mode(&config.RuntimeConfig{ model_dir: gguf_path }) or {
		panic('run_inspect_mode(.gguf) failed: ${err}')
	}

	// Directory containing valid .espack + .gguf inspects cleanly.
	run_inspect_mode(&config.RuntimeConfig{ model_dir: pack_dir }) or {
		panic('run_inspect_mode(pack_dir) failed: ${err}')
	}
}

fn test_run_abliterate_mode_fail_closed_validation() {
	// Missing --model-dir.
	mut no_model := false
	run_abliterate_mode(&config.RuntimeConfig{}, 0, 'pos.txt', 'neg.txt', 'out.st', '', f32(1.0),
		f32(0.0), 4) or {
		assert err.msg().contains('--model-dir')
		no_model = true
	}
	assert no_model

	// Missing --abl-pos-file / --abl-neg-file.
	mut no_pos := false
	run_abliterate_mode(&config.RuntimeConfig{ model_dir: '/nonexistent' }, 0, '', 'neg.txt',
		'out.st', '', f32(1.0), f32(0.0), 4) or {
		assert err.msg().contains('--abl-pos-file')
		no_pos = true
	}
	assert no_pos

	mut no_neg := false
	run_abliterate_mode(&config.RuntimeConfig{ model_dir: '/nonexistent' }, 0, 'pos.txt', '',
		'out.st', '', f32(1.0), f32(0.0), 4) or {
		assert err.msg().contains('--abl-neg-file')
		no_neg = true
	}
	assert no_neg

	// Missing --abl-out.
	mut no_out := false
	run_abliterate_mode(&config.RuntimeConfig{ model_dir: '/nonexistent' }, 0, 'pos.txt', 'neg.txt',
		'', '', f32(1.0), f32(0.0), 4) or {
		assert err.msg().contains('--abl-out')
		no_out = true
	}
	assert no_out

	// Without CUDA runtime (CPU test build), fails closed before touching disk.
	if !cuda.is_cuda_enabled() {
		mut no_cuda := false
		run_abliterate_mode(&config.RuntimeConfig{ model_dir: '/nonexistent' }, 0, 'pos.txt',
			'neg.txt', 'out.st', '', f32(1.0), f32(0.0), 4) or {
			assert err.msg().contains('CUDA runtime')
			no_cuda = true
		}
		assert no_cuda
	}

	// read_abl_prompts validation on missing, blank, and valid files.
	tmp_dir := config.create_private_temp_dir('es_main_abl_test') or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut miss_p := false
	read_abl_prompts(os.join_path(tmp_dir, 'missing.txt')) or {
		assert err.msg().contains('not found')
		miss_p = true
	}
	assert miss_p

	blank_path := os.join_path(tmp_dir, 'blank.txt')
	os.write_file(blank_path, '  \n\t\n') or { panic(err) }
	mut blank_p := false
	read_abl_prompts(blank_path) or {
		assert err.msg().contains('empty')
		blank_p = true
	}
	assert blank_p

	valid_path := os.join_path(tmp_dir, 'prompts.txt')
	os.write_file(valid_path, '  first prompt  \n\nsecond prompt\n') or { panic(err) }
	prompts := read_abl_prompts(valid_path) or { panic('read_abl_prompts failed: ${err}') }
	assert prompts == ['first prompt', 'second prompt']
}

fn test_run_kld_mode_dry_run_paths() {
	tmp_dir := config.create_private_temp_dir('es_kld_dry_run_test') or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	// Empty model_dir takes deterministic CPU/dry-run KLD path.
	run_kld_mode(&config.RuntimeConfig{ deterministic: true }, false, '', '', '')
	// Explicit dry_run=true with non-empty model_dir never opens disk or creates outputs.
	missing_model := os.join_path(tmp_dir, 'nonexistent_model')
	run_kld_mode(&config.RuntimeConfig{ model_dir: missing_model }, true, '', '', '')
	assert !os.exists(missing_model)
	entries := os.ls(tmp_dir) or { panic(err) }
	assert entries.len == 0, 'dry-run KLD must not write files, found: ${entries}'
}

fn test_run_boot_warmup_shapes_and_execution() {
	shapes := plan_warmup_shapes([1, 2, 4, 8, 999], 3, 2)
	assert shapes.len >= 4
	assert shapes[0].rows == 16 && shapes[0].is_prefill
	// 1 and draft+1=4 must be present, and 999 > cap_rows (2*4=8) must be excluded.
	mut rows_seen := []int{}
	for sh in shapes {
		if !sh.is_prefill {
			rows_seen << sh.rows
		}
	}
	assert 1 in rows_seen
	assert 4 in rows_seen
	assert 2 in rows_seen
	assert 8 in rows_seen
	assert 999 !in rows_seen

	// Execute run_boot_warmup on an uninitialized Qwen4ExpModel to verify clean
	// deterministic handling (either finite warmup completion or fail-closed error).
	mut qm := &qwen4.Qwen4ExpModel{}
	snap := config.RuntimeConfig{
		max_batch_size: 1
		max_seq_len:    64
		draft_tokens:   0
		graph_buckets:  [1, 2]
	}
	if executed := run_boot_warmup(mut qm, &snap) {
		assert executed > 0
	} else {
		assert err.msg().len > 0
	}
}

fn test_run_serve_mode_ephemeral_loopback_shutdown_lifecycle() {
	tmp_dir := config.create_private_temp_dir('es_main_serve_test') or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	usage_path := os.join_path(tmp_dir, 'usage.json')
	ledger_path := os.join_path(tmp_dir, 'ledger.jsonl')
	req_log_path := os.join_path(tmp_dir, 'requests.jsonl')
	img_dir := os.join_path(tmp_dir, 'img_models')
	os.mkdir_all(img_dir) or { panic(err) }

	// Verify clamp_startup_sysmem_budgets helper boundaries.
	k0, r0, m0, c0 := clamp_startup_sysmem_budgets(128, 64, 64, u64(1024) * 1024 * 1024)
	assert !c0 && k0 == 128 && r0 == 64 && m0 == 64
	k1, r1, m1, c1 := clamp_startup_sysmem_budgets(200, 100, 100, u64(200) * 1024 * 1024)
	assert c1 && k1 == 100 && r1 == 50 && m1 == 50
	k2, r2, m2, c2 := clamp_startup_sysmem_budgets(100, 50, 50, 0)
	assert c2 && k2 == 0 && r2 == 0 && m2 == 0

	// Pre-trigger shutdown so run_serve_mode binds ephemeral 127.0.0.1:0,
	// initializes all subsystems, skips the accept loop, and runs full shutdown.
	stdatomic.store_i64(&g_shutdown.requested, 1)
	defer {
		stdatomic.store_i64(&g_shutdown.requested, 0)
	}
	mut cfg := config.RuntimeConfig{
		port:                  0
		served_name:           'main-modes-test-model'
		max_batch_size:        1
		max_seq_len:           256
		page_size:             256
		gpu_health_interval_s: 60
		stall_sentinel_s:      0
		exit_if_gpu_dead:      false
		usage_json_path:       usage_path
		ledger_path:           ledger_path
		request_log_path:      req_log_path
		request_log_max_mb:    1
	}
	mut store := config.new_config_store(cfg)
	mut opts := srv_http.ServerOptions{
		host:        '127.0.0.1'
		cache_mode:  'off'
		dry_run:     true
		scoped_auth: security.new_scoped_api_key_store()
	}
	sopt := ServeBootstrapOptions{
		log_format:     'text'
		log_level:      'info'
		img_enabled:    true
		img_models_dir: img_dir
		img_lora_mb:    64
		img_cn_mb:      64
		img_vram_mb:    256
	}
	run_serve_mode(mut store, mut opts, &sopt)

	assert os.is_file(usage_path)
	usage := telemetry.load_usage_json(usage_path) or {
		panic('load_usage_json failed: ${err}')
	}
	assert usage.requests == 0

	assert os.is_file(ledger_path)
	ledger_txt := os.read_file(ledger_path) or { panic(err) }
	assert ledger_txt.contains('shutdown')

	assert os.is_file(req_log_path)
	req_txt := os.read_file(req_log_path) or { panic(err) }
	assert req_txt.contains('/boot')
	assert req_txt.contains('/shutdown')
}

fn test_run_main_with_args_cli_dispatch() {
	// Help flag returns immediately without binding any port.
	run_main_with_args(['--help'])

	// Dry-run serve mode resolves CLI flags + config + planner cleanly.
	run_main_with_args([
		'--dry-run',
		'--host', '127.0.0.1',
		'--port', '18888',
		'--served-name', 'cli-dry-run-test',
		'--max-batch-size', '2',
		'--max-seq-len', '16384',
	])

	// Plan, calibrate, tui, and kld dry-run modes dispatch cleanly.
	run_main_with_args(['--plan', '--max-batch-size', '1', '--max-seq-len', '16384'])
	run_main_with_args(['--calibrate', '--max-batch-size', '1', '--max-seq-len', '16384'])
	run_main_with_args(['--tui', '--served-name', 'cli-tui-test'])
	run_main_with_args(['--kld', '--dry-run'])

	// Inspect mode through full CLI argument parser on a valid .espack file.
	tmp_dir := config.create_private_temp_dir('es_main_cli_test') or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut espack_bytes := runtime.encode_espack_header(runtime.EspackHeader{
		version:       1
		arch:          'qwen3'
		quant:         .q4_k
		tensor_count:  1
		payload_bytes: 32
	})
	for i := 0; i < 32; i++ {
		espack_bytes << u8(i)
	}
	espack_path := os.join_path(tmp_dir, 'cli.espack')
	os.write_file_array(espack_path, espack_bytes) or { panic(err) }
	run_main_with_args(['--inspect', '--model-dir', espack_path])
}
