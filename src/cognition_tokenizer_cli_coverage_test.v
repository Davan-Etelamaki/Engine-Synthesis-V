// Scope: Main CLI helper functions and environment-variable override parsing contracts.
// Targets: parse_env_bool*, sync_cache_mode*, infer_gpu_bw_gbs, is_embedding_only_model, flag/range parsers, apply_env_overrides.
// Invariants: checked parsers reject malformed inputs and EXL3_* aliases override legacy env names with full env restore.
module main

import config
import loader.manifest
import os
import server.http as srv_http
import sys.telemetry

fn test_main_cli_helpers_and_env_overrides() {
	// parse_env_bool & parse_env_bool_checked
	for tr in ['1', 'true', 'TRUE', ' yes ', 'On'] {
		assert parse_env_bool(tr)
		assert parse_env_bool_checked(tr) or { panic('expected true for ${tr}: ${err}') }
	}
	for fl in ['0', 'false', 'no', 'off'] {
		assert !parse_env_bool(fl)
		v := parse_env_bool_checked(fl) or { panic('expected false for ${fl}: ${err}') }
		assert !v
	}
	for bad in ['', 'maybe'] {
		mut rejected := false
		_ = parse_env_bool_checked(bad) or {
			rejected = true
			false
		}
		assert rejected, 'expected parse_env_bool_checked to reject ${bad}'
	}

	// sync_cache_mode
	mut cfg_cm := config.RuntimeConfig{}
	mut opts_cm := srv_http.ServerOptions{}
	sync_cache_mode(mut cfg_cm, mut opts_cm, 'FP16')
	assert opts_cm.cache_mode == 'FP16'
	assert cfg_cm.kv_codec == 'fp16'
	sync_cache_mode(mut cfg_cm, mut opts_cm, 'nvfp4')
	assert opts_cm.cache_mode == 'NVFP4'
	assert cfg_cm.kv_codec == 'nvfp4'
	mut bad_cm := false
	sync_cache_mode_checked(mut cfg_cm, mut opts_cm, 'bogus_codec') or {
		bad_cm = true
	}
	assert bad_cm, 'expected sync_cache_mode_checked to reject bogus_codec'

	// infer_gpu_bw_gbs across named GPUs and compute_cap fallbacks
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: 'NVIDIA B200' }) == 8000.0
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: 'NVIDIA H200' }) == 4800.0
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: 'NVIDIA H100' }) == 3350.0
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: 'NVIDIA RTX PRO 6000' }) == 1792.0
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: 'RTX 4090' }) == 1008.0
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: 'A100 40GB' }) == 1555.0
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: 'A100 80GB' }) == 2039.0
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: 'Jetson Orin' }) == 204.8
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: '', compute_cap: '12.0' }) == 1792.0
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: '', compute_cap: '8.9' }) == 1008.0
	assert infer_gpu_bw_gbs(&telemetry.HostCapabilities{ gpu_name: '', compute_cap: 'unknown' }) == 1008.0

	// is_embedding_only_model
	assert is_embedding_only_model(&manifest.ModelConfig{ model_type: 'embedding_gemma2' })
	assert is_embedding_only_model(&manifest.ModelConfig{ model_type: 'embedding_gemma2_text' })
	assert is_embedding_only_model(&manifest.ModelConfig{ model_type: 'gemma3_text', arch: 'Gemma3Embedding' })
	assert !is_embedding_only_model(&manifest.ModelConfig{ model_type: 'qwen4', arch: 'Qwen4ForCausalLM' })

	// require_flag_val, parse_cli_int_range, parse_cli_f64_range
	v1, i1 := require_flag_val('--port', true, '9000', ['--port=9000'], 0)
	assert v1 == '9000' && i1 == 0
	v2, i2 := require_flag_val('--port', false, '', ['--port', '9001'], 0)
	assert v2 == '9001' && i2 == 1
	assert parse_cli_int_range('--port', ' 8888 ', 1, 65535) == 8888
	assert parse_cli_f64_range('--vram-reserve-gib', ' 4.5 ', 0.0, 64.0) == 4.5

	// apply_env_overrides: verify EXL3_* aliases override legacy names; restore env afterward.
	env_keys := [
		'EXL3_MODEL_PATH',
		'MODEL_PATH',
		'EXL3_PORT',
		'PORT',
		'EXL3_HOST',
		'HOST',
		'EXL3_MAX_BATCH_SIZE',
		'MAX_BATCH_SIZE',
		'EXL3_MAX_SEQ',
		'MAX_SEQ_LEN',
		'EXL3_TOTAL_KV_TOKENS',
		'ESV_VRAM_RESERVE_GIB',
		'EXL3_GRAPH_BUCKETS',
		'EXL3_LOOPED_QWEN',
		'EXL3_LOOPED_QWEN_PASSES',
		'DRY_RUN',
	]
	mut saved := map[string]?string{}
	for k in env_keys {
		saved[k] = os.getenv_opt(k)
	}
	defer {
		for k in env_keys {
			if old := saved[k] {
				os.setenv(k, old, true)
			} else {
				os.unsetenv(k)
			}
		}
	}
	os.setenv('MODEL_PATH', '/legacy/model', true)
	os.setenv('EXL3_MODEL_PATH', '/override/model', true)
	os.setenv('PORT', '7777', true)
	os.setenv('EXL3_PORT', '8899', true)
	os.setenv('HOST', '127.0.0.1', true)
	os.setenv('EXL3_HOST', '0.0.0.0', true)
	os.setenv('MAX_BATCH_SIZE', '4', true)
	os.setenv('EXL3_MAX_BATCH_SIZE', '12', true)
	os.setenv('MAX_SEQ_LEN', '8192', true)
	os.setenv('EXL3_MAX_SEQ', '65536', true)
	os.setenv('EXL3_TOTAL_KV_TOKENS', '2359296', true)
	os.setenv('ESV_VRAM_RESERVE_GIB', '3.5', true)
	os.setenv('EXL3_GRAPH_BUCKETS', '0', true)
	os.setenv('EXL3_LOOPED_QWEN', '1', true)
	os.setenv('EXL3_LOOPED_QWEN_PASSES', '3', true)
	os.setenv('DRY_RUN', '1', true)

	mut cfg := config.RuntimeConfig{}
	mut opts := srv_http.ServerOptions{}
	apply_env_overrides(mut cfg, mut opts)
	assert cfg.model_dir == '/override/model'
	assert cfg.port == 8899
	assert opts.host == '0.0.0.0'
	assert cfg.max_batch_size == 12
	assert cfg.contexts == 12
	assert cfg.max_seq_len == 65536
	assert cfg.total_kv_tokens == 2359296
	assert cfg.vram_reserve_gib == 3.5
	assert cfg.graph_buckets.len == 0
	assert cfg.loop_passes == 3
	assert opts.dry_run
}
