// Scope: RuntimeConfig performance-knob wiring: hot bool/enum reflection, CUDA atomic sync, prefill profiles, buckets.
// Targets: knob_descriptors hot bool/enum arms, cuda.sync_atomic_knobs, effective_sealkv_max_splits, apply_prefill_profile,
//          parse_buckets, validate_startup_kv_codec, effective_vram_reserve_gib, constructor normalization.
// Invariants: Every hot bool/enum descriptor is live-applicable and reflected in snapshot; failed updates are atomic
//             (no epoch/config/CUDA-atomic mutation); KV policy knobs expose safe defaults, hot-apply, and reject invalid values.
module config

import math

fn test_kv_policy_knobs_defaults_bounds_and_apply() {
	// KV policy knobs are first-class RuntimeConfig fields + hot descriptors:
	// DuoAttn/SnapKV/PyramidKV default ON (retention-only, policy-workload
	// validated, opt-out via knobs); AsymCache stays OFF (measured cache
	// residency regression from tile-rounded reclaim batches).
	descs := knob_descriptors()
	names := [
		'duo_attn_enabled', 'duo_attn_retrieval_head_ratio', 'duo_attn_sink_tokens',
		'duo_attn_window_tokens', 'snap_kv_enabled', 'snap_kv_obs_window', 'snap_kv_keep_ratio',
		'pyramid_kv_enabled', 'pyramid_kv_num_layers', 'pyramid_kv_base_budget',
		'pyramid_kv_top_ratio', 'asym_cache_enabled', 'asym_cache_tile_align_pages',
	]
	for name in names {
		assert name in descs, 'missing KV policy knob descriptor ${name}'
		assert descs[name].hot, '${name} must be hot-applicable'
		assert descs[name].typ != ''
	}
	defaults := RuntimeConfig{}
	assert defaults.duo_attn_enabled
	assert math.abs(f64(defaults.duo_attn_retrieval_head_ratio) - 0.25) < 1e-6
	assert defaults.duo_attn_sink_tokens == 4
	assert defaults.duo_attn_window_tokens == 512
	assert defaults.snap_kv_enabled
	assert defaults.snap_kv_obs_window == 32
	assert math.abs(f64(defaults.snap_kv_keep_ratio) - 0.5) < 1e-6
	assert defaults.pyramid_kv_enabled
	assert defaults.pyramid_kv_num_layers == 48
	assert defaults.pyramid_kv_base_budget == 4096
	assert math.abs(f64(defaults.pyramid_kv_top_ratio) - 0.25) < 1e-6
	assert !defaults.asym_cache_enabled
	assert defaults.asym_cache_tile_align_pages == 4
	assert defaults.knob_json_value('duo_attn_enabled') == 'true'
	assert defaults.knob_json_value('duo_attn_retrieval_head_ratio') == '0.250'
	assert defaults.knob_json_value('pyramid_kv_base_budget') == '4096'

	mut store := new_config_store(RuntimeConfig{})
	updates := {
		'duo_attn_enabled':               'true'
		'duo_attn_retrieval_head_ratio':  '0.5'
		'duo_attn_sink_tokens':           '8'
		'duo_attn_window_tokens':         '1024'
		'snap_kv_enabled':                'true'
		'snap_kv_obs_window':             '64'
		'snap_kv_keep_ratio':             '0.75'
		'pyramid_kv_enabled':             'true'
		'pyramid_kv_num_layers':          '16'
		'pyramid_kv_base_budget':         '2048'
		'pyramid_kv_top_ratio':           '0.5'
		'asym_cache_enabled':             'true'
		'asym_cache_tile_align_pages':    '8'
	}
	ep := store.update_knobs(updates) or { panic('KV policy knobs must hot-apply: ${err}') }
	assert ep == 1
	snap := store.snapshot()
	assert snap.duo_attn_enabled
	assert math.abs(f64(snap.duo_attn_retrieval_head_ratio) - 0.5) < 1e-6
	assert snap.duo_attn_sink_tokens == 8 && snap.duo_attn_window_tokens == 1024
	assert snap.snap_kv_enabled && snap.snap_kv_obs_window == 64
	assert math.abs(f64(snap.snap_kv_keep_ratio) - 0.75) < 1e-6
	assert snap.pyramid_kv_enabled && snap.pyramid_kv_num_layers == 16
	assert snap.pyramid_kv_base_budget == 2048
	assert math.abs(f64(snap.pyramid_kv_top_ratio) - 0.5) < 1e-6
	assert snap.asym_cache_enabled && snap.asym_cache_tile_align_pages == 8
	for name in names {
		assert snap.knob_json_value(name) != 'null', '${name} missing from snapshot'
	}

	// Invalid values are rejected atomically without changing epoch/config.
	for bad in [
		['duo_attn_retrieval_head_ratio', '1.5'],
		['snap_kv_keep_ratio', '-0.1'],
		['pyramid_kv_num_layers', '0'],
		['pyramid_kv_base_budget', '0'],
		['asym_cache_tile_align_pages', '0'],
		['duo_attn_sink_tokens', '-1'],
	] {
		before_epoch := store.snapshot().epoch
		before := store.snapshot()
		mut rejected := false
		store.set_knob(bad[0], bad[1]) or { rejected = true }
		assert rejected, '${bad[0]}=${bad[1]} must be rejected'
		assert store.snapshot().epoch == before_epoch
		assert store.snapshot().knob_json_value(bad[0]) == before.knob_json_value(bad[0])
	}

	// Explicit opt-out works again through the same hot path.
	store.set_knob('duo_attn_enabled', 'false') or { panic('${err}') }
	assert !store.snapshot().duo_attn_enabled
}

fn test_hot_atomic_knob_updates_reflect_in_snapshot_and_fail_atomic() {
	// CUDA-side getter reflection is asserted in runtime_config_atomic_sync_gpu_test.v
	// (the CPU test link uses no-op es_* stubs for host-side atomic toggles).
	mut store := new_config_store(RuntimeConfig{})
	ep1 := store.update_knobs({
		'prefill_nvfp4_enabled':     'false'
		'moe_ballot_verify_enabled': 'true'
		'nvfp4_4over6_enabled':      'false'
		'moe_lda_enabled':           'false'
		'deterministic':             'true'
		'pdl_enabled':               'false'
	}) or { panic('valid atomic knob update failed: ${err}') }
	assert ep1 == 1
	snap1 := store.snapshot()
	assert !snap1.prefill_nvfp4_enabled && snap1.moe_ballot_verify_enabled
	assert !snap1.nvfp4_4over6_enabled && !snap1.moe_lda_enabled && snap1.deterministic
	assert !snap1.pdl_enabled

	ep2 := store.update_knobs({
		'prefill_nvfp4_enabled':     'true'
		'moe_ballot_verify_enabled': 'false'
		'nvfp4_4over6_enabled':      'true'
		'moe_lda_enabled':           'true'
		'deterministic':             'false'
		'pdl_enabled':               'true'
	}) or { panic('restore atomic knob update failed: ${err}') }
	assert ep2 == 2
	snap2 := store.snapshot()
	assert snap2.prefill_nvfp4_enabled && !snap2.moe_ballot_verify_enabled
	assert snap2.nvfp4_4over6_enabled && snap2.moe_lda_enabled && !snap2.deterministic
	assert snap2.pdl_enabled

	// A failed update must leave epoch and config untouched.
	mut bad_failed := false
	store.update_knobs({
		'prefill_nvfp4_enabled': 'false'
		'moe_conf_thresh':       'not-a-float'
	}) or {
		bad_failed = true
		u64(0)
	}
	assert bad_failed
	assert store.snapshot().epoch == ep2
	assert store.snapshot().prefill_nvfp4_enabled
}

fn test_effective_sealkv_max_splits_override_and_bounds() {
	assert effective_sealkv_max_splits(RuntimeConfig{}) == 0
	assert effective_sealkv_max_splits(RuntimeConfig{
		async_attn_enabled: true
	}) == 32
	assert effective_sealkv_max_splits(RuntimeConfig{
		async_attn_max_splits: 12
	}) == 12
	// Explicit max_splits wins over the async_attn_enabled default of 32.
	assert effective_sealkv_max_splits(RuntimeConfig{
		async_attn_enabled:    true
		async_attn_max_splits: 12
	}) == 12
	assert effective_sealkv_max_splits(RuntimeConfig{
		async_attn_enabled:    true
		async_attn_max_splits: 128
	}) == 128

	mut store := new_config_store(RuntimeConfig{})
	assert store.set_knob('async_attn_max_splits', '64') or { panic('${err}') } == 1
	assert store.snapshot().async_attn_max_splits == 64
	assert effective_sealkv_max_splits(store.snapshot()) == 64
	ep := store.snapshot().epoch
	for bad in ['-1', '129'] {
		mut rejected := false
		store.set_knob('async_attn_max_splits', bad) or {
			rejected = true
			u64(0)
		}
		assert rejected, 'async_attn_max_splits=${bad} must be rejected'
	}
	assert store.snapshot().epoch == ep
	assert store.snapshot().async_attn_max_splits == 64
	// async_attn_enabled defaults off; explicit enable is reflected.
	assert !store.snapshot().async_attn_enabled
	store.set_knob('async_attn_enabled', 'true') or { panic('${err}') }
	assert effective_sealkv_max_splits(store.snapshot()) == 64
	store.set_knob('async_attn_max_splits', '0') or { panic('${err}') }
	assert effective_sealkv_max_splits(store.snapshot()) == 32
}

fn test_hot_bool_and_enum_knobs_are_wired_and_reflected() {
	descs := knob_descriptors()
	defaults := RuntimeConfig{}
	mut store := new_config_store(RuntimeConfig{})

	// Every hot bool knob accepts true and false and the snapshot reflects the applied value.
	for name, d in descs {
		if d.typ != 'bool' || !d.hot {
			continue
		}
		for val in ['true', 'false'] {
			store.set_knob(name, val) or { panic('bool knob ${name}=${val} failed: ${err}') }
			assert store.snapshot().knob_json_value(name) == val, 'bool knob ${name} not reflected after ${val}'
		}
		// Restore default.
		def_val := defaults.knob_json_value(name)
		store.set_knob(name, def_val) or { panic('restore bool ${name} failed: ${err}') }
		assert store.snapshot().knob_json_value(name) == def_val
	}

	// Every hot enum knob accepts each descriptor enum value and reflects it in the snapshot.
	for name, d in descs {
		if d.typ != 'enum' || !d.hot {
			continue
		}
		assert d.enum_values.len > 0, 'enum knob ${name} must declare enum_values'
		for val in d.enum_values {
			store.set_knob(name, val) or { panic('enum knob ${name}=${val} failed: ${err}') }
			assert store.snapshot().knob_json_value(name) == '"${val}"',
				'enum knob ${name} not reflected after ${val}'
		}
		def_val := defaults.knob_json_value(name)
		store.set_knob(name, def_val.trim('"')) or {
			panic('restore enum ${name} failed: ${err}')
		}
	}
}

fn test_prefill_profile_chunk_caps_and_tagged_rejection() {
	// Profiles apply their canonical chunk/shared/yield/latency values when uncapped.
	mut big := RuntimeConfig{
		max_seq_len: 393216
	}
	apply_prefill_profile(mut big, 'balanced') or { panic('${err}') }
	assert big.prefill_profile == 'balanced'
	assert big.chunk_size == 16384
	assert big.shared_chunk_size == 4096
	assert big.prefill_yield_chunks == 0
	assert big.sloweave_target_itl_ms == 150
	apply_prefill_profile(mut big, 'throughput') or { panic('${err}') }
	assert big.prefill_profile == 'throughput'
	assert big.chunk_size == 32768
	assert big.shared_chunk_size == 8192
	assert big.prefill_yield_chunks == 0
	assert big.sloweave_target_itl_ms == 250
	apply_prefill_profile(mut big, 'interactive') or { panic('${err}') }
	assert big.prefill_profile == 'low_latency'
	assert big.chunk_size == 4096
	assert big.shared_chunk_size == 2048
	assert big.prefill_yield_chunks == 2
	assert big.sloweave_target_itl_ms == 50
	apply_prefill_profile(mut big, 'eco') or { panic('${err}') }
	assert big.prefill_profile == 'eco'
	assert big.chunk_size == 2048
	assert big.shared_chunk_size == 1024
	assert big.prefill_yield_chunks == 4
	assert big.sloweave_target_itl_ms == 200
	// Alias tokens normalize to canonical profile names.
	apply_prefill_profile(mut big, 'default') or { panic('${err}') }
	assert big.prefill_profile == 'balanced'
	apply_prefill_profile(mut big, 'memory') or { panic('${err}') }
	assert big.prefill_profile == 'eco'
	apply_prefill_profile(mut big, 'batch') or { panic('${err}') }
	assert big.prefill_profile == 'throughput'

	// Chunk/shared are capped to max_seq_len and shared_chunk_size to chunk_size.
	mut small := RuntimeConfig{
		max_seq_len: 4096
	}
	apply_prefill_profile(mut small, 'throughput') or { panic('${err}') }
	assert small.prefill_profile == 'throughput'
	assert small.chunk_size == 4096
	assert small.shared_chunk_size == 4096
	// balanced asks for 16384/4096 under max_seq_len=4096 => both cap to 4096/4096.
	apply_prefill_profile(mut small, 'balanced') or { panic('${err}') }
	assert small.chunk_size == 4096
	assert small.shared_chunk_size == 4096

	mut rejected := false
	mut msg := ''
	apply_prefill_profile(mut big, 'turbo') or {
		rejected = true
		msg = err.msg()
	}
	assert rejected
	clean, had, v := split_violation(msg)
	assert had
	assert clean.contains('prefill_profile must be balanced')
	assert v.param == 'prefill_profile'
	assert v.code == 'enum_values'
	// Failed profile leaves the prior profile intact.
	assert big.prefill_profile == 'throughput'

	// Hot knob path uses the same function and rejects invalid profiles atomically.
	mut store := new_config_store(RuntimeConfig{})
	assert store.set_knob('prefill_profile', 'low_latency') or { panic('${err}') } == 1
	assert store.snapshot().prefill_profile == 'low_latency'
	ep := store.snapshot().epoch
	store.set_knob('prefill_profile', 'nope') or {
		u64(0)
	}
	assert store.snapshot().epoch == ep
	assert store.snapshot().prefill_profile == 'low_latency'
}

fn test_graph_buckets_parse_apply_and_disable() {
	// Parsing: sorted, whitespace tolerated, off sentinels disable.
	assert (parse_buckets('off') or { panic('${err}') }).len == 0
	assert (parse_buckets('0') or { panic('${err}') }).len == 0
	assert (parse_buckets(' OFF ') or { panic('${err}') }).len == 0
	assert (parse_buckets('false') or { panic('${err}') }).len == 0
	sorted := parse_buckets(' 8 , 4, 4, 16, 1 ') or { panic('${err}') }
	assert sorted == [1, 4, 4, 8, 16]
	mut bad := false
	parse_buckets(',,,') or {
		bad = true
		[]int{}
	}
	assert bad
	bad = false
	parse_buckets('0,4') or {
		bad = true
		[]int{}
	}
	assert bad
	bad = false
	parse_buckets('8193') or {
		bad = true
		[]int{}
	}
	assert bad
	bad = false
	parse_buckets('abc') or {
		bad = true
		[]int{}
	}
	assert bad

	mut store := new_config_store(RuntimeConfig{})
	assert store.snapshot().graph_buckets.len > 0
	assert store.set_knob('graph_buckets', '256,1') or { panic('${err}') } == 1
	assert store.snapshot().graph_buckets == [1, 256]
	assert !store.snapshot().knobs_json(false).contains('"graph_buckets_empty":true')
	assert store.snapshot().knobs_json(false).contains('"graph_buckets_empty":false')
	store.set_knob('graph_buckets', 'off') or { panic('${err}') }
	assert store.snapshot().graph_buckets.len == 0
	assert store.snapshot().knobs_json(false).contains('"graph_buckets_empty":true')
}

fn test_startup_codec_vram_reserve_context_and_tiny_defaults() {
	// Startup codec gate only implements GPU paged nvfp4/fp16.
	validate_startup_kv_codec('nvfp4') or { panic('${err}') }
	validate_startup_kv_codec('fp16') or { panic('${err}') }
	validate_startup_kv_codec(' NVFP4 ') or { panic('${err}') }
	for bad in ['fp8', 'fp8_e4m3', 'q8', 'turbo4', 'tq3', 'aqua_kv', ''] {
		mut rejected := false
		validate_startup_kv_codec(bad) or {
			rejected = true
		}
		assert rejected, 'kv codec ${bad} must be rejected at startup'
	}

	// VRAM reserve: explicit positive wins; otherwise max(1.5 GiB, total/32).
	assert effective_vram_reserve_gib(0.0, 0.0) == 1.5
	assert effective_vram_reserve_gib(0.0, 16.0) == 1.5
	assert effective_vram_reserve_gib(0.0, 48.0) == 1.5
	assert effective_vram_reserve_gib(0.0, 64.0) == 2.0
	assert effective_vram_reserve_gib(2.5, 64.0) == 2.5
	assert effective_vram_reserve_gib(-1.0, 64.0) == 2.0

	// total_context_tokens: explicit total_kv_tokens wins, else contexts*max_seq_len.
	assert total_context_tokens(RuntimeConfig{
		contexts:       6
		max_seq_len:    393216
		total_kv_tokens: 0
	}) == 6 * 393216
	assert total_context_tokens(RuntimeConfig{
		contexts:       2
		max_seq_len:    1024
		total_kv_tokens: 999
	}) == 999
	assert total_context_tokens(RuntimeConfig{
		contexts:    0
		max_seq_len: 1024
	}) == default_contexts * 1024

	// Constructor normalization: zero batch/context default, draft/mtp sync, disk limits sync.
	norm := new_config_store(RuntimeConfig{
		contexts:            0
		max_batch_size:      0
		draft_tokens:        -1
		mtp_draft_tokens:    5
		disk_tier_limit_gb:  0
		disk_cache_mb:       2048
	}).snapshot()
	assert norm.contexts == default_contexts
	assert norm.max_batch_size == default_contexts
	assert norm.draft_tokens == 5
	assert norm.mtp_draft_tokens == 5
	assert norm.disk_tier_limit_gb == 2
	assert norm.disk_cache_mb == 2048
	norm2 := new_config_store(RuntimeConfig{
		draft_tokens:       4
		mtp_draft_tokens:   -1
		disk_tier_limit_gb: 3
		disk_cache_mb:      0
	}).snapshot()
	assert norm2.draft_tokens == 4 && norm2.mtp_draft_tokens == 4
	assert norm2.disk_tier_limit_gb == 3 && norm2.disk_cache_mb == 3072

	// Demo-tiny profile fields.
	mut tiny := RuntimeConfig{}
	apply_demo_tiny_defaults(mut tiny)
	assert tiny.demo_tiny
	assert tiny.served_name == 'esv-demo-tiny'
	assert tiny.max_batch_size == 2 && tiny.contexts == 2
	assert tiny.max_seq_len == 2048
	assert tiny.chunk_size == 512 && tiny.shared_chunk_size == 256
	assert tiny.sysmem_kv_mb == 64 && tiny.sysmem_recurrent_mb == 16
	assert tiny.sysmem_multimodal_mb == 16
	assert tiny.disk_cache_mb == 0 && tiny.disk_tier_limit_gb == 0
	assert !tiny.warmup
	validate_config(tiny) or { panic('tiny defaults must validate: ${err}') }

	// Sensitive/boot fields are redacted or reflected correctly in knobs_json.
	secret := new_config_store(RuntimeConfig{
		served_name: 'perf-test'
		api_key:     'secret-token'
	}).snapshot()
	assert secret.knob_json_value('api_key') == '""'
	assert !secret.knobs_json(true).contains('secret-token')
	assert secret.knobs_json(true).contains('"descriptors":')
}
