// Scope: Runtime configuration defaults, knob descriptors, and hot-apply validation.
// Targets: draft mode, server tools, guard enums, braid/orbital KV, GDN toggles, and banded LM-head flags.
// Invariants: invalid enum rejection and boot-only knobs refused during live hot-apply.
module config

import json2
import math
import os

fn test_draft_mode_knob_descriptor_includes_dflash() {
	descs := knob_descriptors()
	assert 'draft_mode' in descs
	dm := descs['draft_mode']
	assert dm.typ == 'enum'
	assert dm.hot
	assert 'dflash' in dm.enum_values
	assert dm.enum_values == ['mtp', 'hybrid', 'dflash', 'ngram', 'off']
}

fn test_server_tools_and_guard_defaults() {
	cfg := RuntimeConfig{}
	assert cfg.server_tools_enabled == true
	assert cfg.searxng_url == 'http://127.0.0.1:8080'
	assert cfg.web_fetch_allowed_nets == ''
	assert cfg.obscura_bin == ''
	assert cfg.memory_data_dir == ''
	assert cfg.image_agent_blob_offload_dir == ''
	assert cfg.guard_score_mode == 'receipt'
	assert cfg.image_guard_mode == 'replace'
	validate_config(cfg) or { panic('default config should be valid: ${err}') }
}

fn test_server_tools_and_guard_descriptors() {
	descs := knob_descriptors()
	for name in ['server_tools_enabled', 'searxng_url', 'guard_score_mode', 'image_guard_mode'] {
		assert name in descs
		assert descs[name].hot
	}
	for name in ['web_fetch_allowed_nets', 'obscura_bin', 'memory_data_dir',
		'image_agent_blob_offload_dir'] {
		assert name in descs
		assert !descs[name].hot
	}
	assert descs['server_tools_enabled'].typ == 'bool'
	assert descs['searxng_url'].typ == 'string'
	assert descs['web_fetch_allowed_nets'].typ == 'string'
	assert descs['obscura_bin'].typ == 'string'
	assert descs['memory_data_dir'].typ == 'string'
	assert descs['image_agent_blob_offload_dir'].typ == 'string'
	assert descs['guard_score_mode'].typ == 'enum'
	assert descs['guard_score_mode'].enum_values == ['off', 'receipt', 'enforce']
	assert descs['image_guard_mode'].typ == 'enum'
	assert descs['image_guard_mode'].enum_values == ['upscale', 'replace', 'reject']
}

fn test_server_tools_and_guard_apply_knob() {
	mut store := new_config_store(RuntimeConfig{})
	store.set_knob('server_tools_enabled', 'false') or { panic('apply failed: ${err}') }
	store.set_knob('searxng_url', 'http://127.0.0.1:9090') or { panic('apply failed: ${err}') }
	store.set_knob('guard_score_mode', 'enforce') or { panic('apply failed: ${err}') }
	store.set_knob('image_guard_mode', 'reject') or { panic('apply failed: ${err}') }

	// Security-sensitive paths and network allowlists must be boot-hard (reject hot mutation).
	for key, val in {
		'web_fetch_allowed_nets':       '127.0.0.0/8,10.0.0.0/8'
		'obscura_bin':                  '/usr/local/bin/obscura'
		'memory_data_dir':              '/var/lib/esv/memory'
		'image_agent_blob_offload_dir': '/var/lib/esv/agent_blobs'
	} {
		mut rejected := false
		store.set_knob(key, val) or {
			rejected = err.msg().contains('boot-hard')
		}
		assert rejected, 'expected boot-hard rejection for ${key}'
	}

	snap := store.snapshot()
	assert snap.server_tools_enabled == false
	assert snap.searxng_url == 'http://127.0.0.1:9090'
	assert snap.web_fetch_allowed_nets == ''
	assert snap.obscura_bin == ''
	assert snap.memory_data_dir == ''
	assert snap.image_agent_blob_offload_dir == ''
	assert snap.guard_score_mode == 'enforce'
	assert snap.image_guard_mode == 'reject'

	assert snap.knob_json_value('server_tools_enabled') == 'false'
	assert snap.knob_json_value('searxng_url') == '"http://127.0.0.1:9090"'
	assert snap.knob_json_value('guard_score_mode') == '"enforce"'
	assert snap.knob_json_value('image_guard_mode') == '"reject"'
}

fn test_guard_enum_rejection() {
	mut store := new_config_store(RuntimeConfig{})
	if _ := store.set_knob('guard_score_mode', 'invalid_mode') {
		assert false, 'expected guard_score_mode invalid_mode to be rejected'
	}
	if _ := store.set_knob('image_guard_mode', 'blur') {
		assert false, 'expected image_guard_mode blur to be rejected'
	}
	snap := store.snapshot()
	assert snap.guard_score_mode == 'receipt'
	assert snap.image_guard_mode == 'replace'
}

fn test_braid_kv_and_sgf_orbital_knobs() {
	cfg := RuntimeConfig{}
	assert cfg.braid_kv_enabled == true
	assert cfg.sgf_orbital_enabled == true
	validate_config(cfg) or { panic('default config should be valid: ${err}') }

	descs := knob_descriptors()
	for name in ['braid_kv_enabled', 'sgf_orbital_enabled'] {
		assert name in descs
		assert descs[name].hot
		assert descs[name].typ == 'bool'
	}
	assert 'aqua_kv' in descs['kv_codec'].enum_values

	mut aqua_cfg := RuntimeConfig{
		kv_codec: 'aqua_kv'
	}
	validate_config(aqua_cfg) or { panic('aqua_kv kv_codec should be valid: ${err}') }

	mut store := new_config_store(RuntimeConfig{})
	store.set_knob('braid_kv_enabled', 'false') or { panic('apply failed: ${err}') }
	store.set_knob('sgf_orbital_enabled', 'false') or { panic('apply failed: ${err}') }
	snap := store.snapshot()
	assert snap.braid_kv_enabled == false
	assert snap.sgf_orbital_enabled == false
	assert snap.knob_json_value('braid_kv_enabled') == 'false'
	assert snap.knob_json_value('sgf_orbital_enabled') == 'false'
}

fn test_gdn_and_safe_runtime_knobs_live_toggle_and_boot_hard_reject() {
	descs := knob_descriptors()
	// Safe runtime GDN/compute knobs are hot: true and live-toggleable.
	for name in ['gdn_state_int8', 'gdn_state_ef_enabled', 'gdn_staged', 'hc_int8', 'hc_int4',
		'gr_coop_enabled', 'gdn_state_fp8s_mode', 'gdn_state_fp32_mask',
		'radix_tomography_refresh_interval', 'kv_wavefront_budget_enabled',
		'think_tombstone_rope_enabled'] {
		assert name in descs
		assert descs[name].hot
	}
	mut store := new_config_store(RuntimeConfig{})
	ep := store.update_knobs({
		'gdn_state_int8':                    'true'
		'gdn_state_ef_enabled':              'false'
		'gdn_staged':                        'false'
		'gdn_state_fp8s_mode':               '1'
		'gdn_state_fp32_mask':               '0x3'
		'radix_tomography_refresh_interval': '8'
		'kv_wavefront_budget_enabled':       'true'
		'think_tombstone_rope_enabled':      'true'
	}) or { panic('safe runtime GDN knobs should live-toggle: ${err}') }
	assert ep == 1
	snap := store.snapshot()
	assert snap.gdn_state_int8 == true
	assert snap.gdn_state_ef_enabled == false
	assert snap.gdn_staged == false
	assert snap.gdn_state_fp8s_mode == 1
	assert snap.gdn_state_fp32_mask == 3
	assert snap.radix_tomography_refresh_interval == 8
	assert snap.kv_wavefront_budget_enabled == true
	assert snap.think_tombstone_rope_enabled == true
	assert fmt_num(descs['gdn_state_fp32_mask'].max_v) == '18446744073709551615'
	assert fmt_num(0.0) == '0'
	assert fmt_num(-1.0) == '-1'
	assert fmt_num(393216.0) == '393216'
	assert fmt_num(0.25) == '0.25'
	assert knob_descriptors_json().contains('"gdn_state_fp32_mask":{"type":"int","unit":"bitmask","min":0,"max":18446744073709551615,')

	// Boot-only allocation knobs (including gdn_state_f16, which sizes the GPU SSM arena 2x)
	// must be hot: false and rejected with boot_hard.
	for hard in ['model_dir', 'max_seq_len', 'disk_tier_path', 'gdn_state_f16', 'kv_codec',
		'max_batch_size'] {
		assert hard in descs
		assert !descs[hard].hot
		mut rejected := false
		if _ := store.set_knob(hard, 'false') {
			rejected = false
		} else {
			_, has_v, v := split_violation('${err}')
			assert has_v
			assert v.code == 'boot_hard'
			rejected = true
		}
		assert rejected, 'expected boot-hard knob ${hard} to be rejected'
	}
	assert !descs['vram_reserve_gib'].hot
}

fn test_dflash_banded_lm_enabled_knob() {
	cfg := RuntimeConfig{}
	assert cfg.dflash_banded_lm_enabled == true
	validate_config(cfg) or { panic('default config should be valid: ${err}') }

	descs := knob_descriptors()
	assert 'dflash_banded_lm_enabled' in descs
	assert descs['dflash_banded_lm_enabled'].hot
	assert descs['dflash_banded_lm_enabled'].typ == 'bool'

	mut store := new_config_store(RuntimeConfig{})
	store.set_knob('dflash_banded_lm_enabled', 'false') or { panic('apply failed: ${err}') }
	snap := store.snapshot()
	assert snap.dflash_banded_lm_enabled == false
	assert snap.knob_json_value('dflash_banded_lm_enabled') == 'false'
}

fn test_private_runtime_dirs_and_restore_snapshot() {
	orig_env := get_runtime_dirs_env()
	defer {
		set_runtime_dirs_env(orig_env)
	}

	// create_private_temp_dir sanitizes traversal chars and creates an isolated 0700 directory.
	tmp_base := create_private_temp_dir('esv/test..cfg') or { panic(err) }
	defer {
		os.rmdir_all(tmp_base) or {}
	}
	assert os.is_dir(tmp_base)
	assert !os.file_name(tmp_base).contains('..')

	// private_runtime_base_dir prefers valid absolute XDG_RUNTIME_DIR and falls back otherwise.
	set_runtime_dirs_env(RuntimeDirsEnv{
		xdg_runtime_dir: tmp_base
	})
	assert private_runtime_base_dir() == os.join_path(tmp_base, 'engine-synthesis')
	assert private_runtime_base_dir_for(RuntimeDirsEnv{
		xdg_runtime_dir: tmp_base
	}) == os.join_path(tmp_base, 'engine-synthesis')
	set_runtime_dirs_env(RuntimeDirsEnv{
		xdg_runtime_dir: 'relative/xdg'
	})
	assert private_runtime_base_dir().starts_with(os.join_path(os.temp_dir(), 'engine-synthesis-'))
	set_runtime_dirs_env(RuntimeDirsEnv{})
	assert private_runtime_base_dir().starts_with(os.join_path(os.temp_dir(), 'engine-synthesis-'))

	// restore_snapshot restores exact prior config, epoch, and isolates graph_buckets slice.
	mut initial_buckets := [1, 2, 4]
	mut store := new_config_store(RuntimeConfig{
		served_name:   'orig-model'
		graph_buckets: initial_buckets
	})
	prev := store.snapshot()
	store.set_knob('served_name', 'changed-model') or { panic(err) }
	assert store.snapshot().served_name == 'changed-model'
	assert store.snapshot().epoch == prev.epoch + 1
	store.restore_snapshot(prev)
	restored := store.snapshot()
	assert restored.served_name == 'orig-model'
	assert restored.epoch == prev.epoch
	assert restored.graph_buckets == [1, 2, 4]
}

fn test_private_cache_base_dir_and_disk_tier_default() {
	orig_env := get_runtime_dirs_env()
	defer {
		set_runtime_dirs_env(orig_env)
	}

	tmp_root := create_private_temp_dir('esv_cache_test') or { panic(err) }
	defer {
		os.rmdir_all(tmp_root) or {}
	}
	rt_dir := os.join_path(tmp_root, 'runtime')
	home_dir := os.join_path(tmp_root, 'home')
	cache_dir := os.join_path(tmp_root, 'custom_cache')
	os.mkdir_all(rt_dir) or { panic(err) }
	os.mkdir_all(home_dir) or { panic(err) }
	os.mkdir_all(cache_dir) or { panic(err) }

	// Valid absolute xdg_cache_home outside xdg_runtime_dir is preferred.
	set_runtime_dirs_env(RuntimeDirsEnv{
		xdg_runtime_dir: rt_dir
		xdg_cache_home:  cache_dir
		home:            home_dir
	})
	assert private_cache_base_dir() == os.join_path(cache_dir, 'engine-synthesis')
	assert private_cache_base_dir_for(RuntimeDirsEnv{
		xdg_runtime_dir: rt_dir
		xdg_cache_home:  cache_dir
		home:            home_dir
	}) == os.join_path(cache_dir, 'engine-synthesis')

	// Relative xdg_cache_home is rejected and falls back to $HOME/.cache/engine-synthesis.
	set_runtime_dirs_env(RuntimeDirsEnv{
		xdg_runtime_dir: rt_dir
		xdg_cache_home:  'relative/cache'
		home:            home_dir
	})
	assert private_cache_base_dir() == os.join_path(home_dir, '.cache', 'engine-synthesis')

	// xdg_cache_home equal to or nested inside xdg_runtime_dir is rejected.
	set_runtime_dirs_env(RuntimeDirsEnv{
		xdg_runtime_dir: rt_dir
		xdg_cache_home:  rt_dir
		home:            home_dir
	})
	assert private_cache_base_dir() == os.join_path(home_dir, '.cache', 'engine-synthesis')
	set_runtime_dirs_env(RuntimeDirsEnv{
		xdg_runtime_dir: rt_dir
		xdg_cache_home:  os.join_path(rt_dir, 'subcache')
		home:            home_dir
	})
	assert private_cache_base_dir() == os.join_path(home_dir, '.cache', 'engine-synthesis')

	// Unset xdg_cache_home falls back to $HOME/.cache/engine-synthesis.
	set_runtime_dirs_env(RuntimeDirsEnv{
		xdg_runtime_dir: rt_dir
		home:            home_dir
	})
	assert private_cache_base_dir() == os.join_path(home_dir, '.cache', 'engine-synthesis')

	// RuntimeConfig{}.disk_tier_path must never default inside xdg_runtime_dir.
	cfg_with_rt := RuntimeConfig{}
	assert !cfg_with_rt.disk_tier_path.starts_with(rt_dir)
	assert cfg_with_rt.disk_tier_path == os.join_path(home_dir, '.cache', 'engine-synthesis',
		'es_disk_tier')

	// Unset home falls back to os.temp_dir()/engine-synthesis-cache-<euid>.
	set_runtime_dirs_env(RuntimeDirsEnv{
		xdg_runtime_dir: rt_dir
	})
	expected_tmp := os.join_path(os.temp_dir(), 'engine-synthesis-cache-${os.geteuid()}')
	assert private_cache_base_dir() == expected_tmp
	cfg_no_home := RuntimeConfig{}
	assert !cfg_no_home.disk_tier_path.starts_with(rt_dir)
	assert cfg_no_home.disk_tier_path == os.join_path(expected_tmp, 'es_disk_tier')
}

fn test_update_knobs_deterministic_sorted_order() {
	mut store := new_config_store(RuntimeConfig{
		max_seq_len:       4096
		chunk_size:        512
		shared_chunk_size: 256
	})
	ep1 := store.update_knobs({
		'shared_chunk_size': '1024'
		'chunk_size':        '2048'
	}) or { panic('sorted update_knobs should apply chunk_size before shared_chunk_size: ${err}') }
	assert ep1 == 1
	snap1 := store.snapshot()
	assert snap1.chunk_size == 2048
	assert snap1.shared_chunk_size == 1024

	// Reversed dependency: chunk_size=512 applies before shared_chunk_size=1024,
	// so the batch must deterministically fail without mutating state or epoch.
	if _ := store.update_knobs({
		'shared_chunk_size': '1024'
		'chunk_size':        '512'
	}) {
		assert false, 'expected shared_chunk_size > chunk_size to be rejected deterministically'
	}
	snap2 := store.snapshot()
	assert snap2.epoch == ep1
	assert snap2.chunk_size == 2048
	assert snap2.shared_chunk_size == 1024
}

fn test_perf_efficiency_defaults_on_and_opt_out() {
	cfg := RuntimeConfig{}
	// Safe perf/efficiency defaults enabled by default.
	assert cfg.spec_tree_enabled == true
	assert cfg.dflash_block2_enabled == true
	assert cfg.ngram_ram == true
	// Safe row-wise signed INT8 DFlash MLP and scratch-safe prefill head alias.
	assert cfg.dflash_mlp_fp8 == true
	assert cfg.prefill_head_alias == true
	// Unproven/lossy defaults stay off.
	assert cfg.batch_spec_enabled == false
	assert cfg.gdn_state_int8 == false
	assert cfg.async_attn_enabled == false
	assert cfg.sparse_spec_enabled == false
	assert cfg.photon_enabled == false
	assert cfg.qsa_sparse_enabled == false
	assert cfg.moe_conf_topk == false
	assert cfg.moe_ballot_verify_enabled == false
	validate_config(cfg) or { panic('default config should be valid: ${err}') }

	// Explicit opt-out of hot knobs is preserved.
	mut store := new_config_store(RuntimeConfig{})
	store.set_knob('spec_tree_enabled', 'false') or { panic('opt-out spec_tree failed: ${err}') }
	store.set_knob('dflash_block2_enabled', 'false') or { panic('opt-out dflash_block2 failed: ${err}') }
	store.set_knob('dflash_mlp_fp8', 'false') or { panic('opt-out dflash_mlp_fp8 failed: ${err}') }
	snap := store.snapshot()
	assert snap.spec_tree_enabled == false
	assert snap.dflash_block2_enabled == false
	assert snap.dflash_mlp_fp8 == false
	assert snap.knob_json_value('spec_tree_enabled') == 'false'
	assert snap.knob_json_value('dflash_block2_enabled') == 'false'
	assert snap.knob_json_value('dflash_mlp_fp8') == 'false'

	// Explicit opt-out of boot-hard ngram_ram is preserved through constructor+snapshot.
	off := new_config_store(RuntimeConfig{ ngram_ram: false }).snapshot()
	assert off.ngram_ram == false
	assert off.knob_json_value('ngram_ram') == 'false'
	validate_config(off) or { panic('opt-out config should be valid: ${err}') }
}

fn test_validate_config_vram_reserve_bounds_and_finiteness() {
	// Boundary-inclusive valid values: 0.0 and 64.0 inclusive.
	for ok_gib in [f64(0.0), f64(1.5), f64(64.0)] {
		validate_config(RuntimeConfig{
			vram_reserve_gib: ok_gib
		}) or { panic('vram_reserve_gib=${ok_gib} should be valid: ${err}') }
	}
	// Both out-of-range directions plus NaN/Inf must be rejected; the lower and
	// upper bounds are joined by OR, so either side must reject on its own.
	for bad_gib in [f64(-0.001), f64(-1.0), f64(64.001), f64(128.0), math.nan(), math.inf(1),
		math.inf(-1)] {
		mut rejected := false
		mut msg := ''
		validate_config(RuntimeConfig{
			vram_reserve_gib: bad_gib
		}) or {
			rejected = true
			msg = err.msg()
		}
		assert rejected, 'vram_reserve_gib=${bad_gib} must be rejected'
		assert msg.contains('vram_reserve_gib'), 'unexpected error: ${msg}'
	}
}

fn test_validate_config_graph_buckets_bounds() {
	// Empty and inclusive boundary values 1 and 8192 are valid.
	for ok_buckets in [[]int{}, [1], [8192], [1, 4, 8192]] {
		validate_config(RuntimeConfig{
			graph_buckets: ok_buckets
		}) or { panic('graph_buckets=${ok_buckets} should be valid: ${err}') }
	}
	// Each side of `b < 1 || b > 8192` must independently reject (one true + one false).
	for bad_bucket in [-1, 0, 8193, 16384] {
		mut rejected := false
		mut msg := ''
		validate_config(RuntimeConfig{
			graph_buckets: [bad_bucket]
		}) or {
			rejected = true
			msg = err.msg()
		}
		assert rejected, 'graph_buckets=[${bad_bucket}] must be rejected'
		assert msg.contains('graph_buckets'), 'unexpected error: ${msg}'
	}
}

fn test_is_path_within_root_base_boundary() {
	// When base is '/', norm_base.len == 0; test each side of
	// `norm_path.starts_with('/') || norm_path.len == 0` independently.
	assert is_path_within('/var/cache', '/') == true
	assert is_path_within('/', '/') == true
	assert is_path_within('relative/path', '/') == false
	// Non-root base: exact match, nested path, prefix-collision sibling, and unrelated path.
	assert is_path_within('/run/user', '/run/user') == true
	assert is_path_within('/run/user/sub', '/run/user') == true
	assert is_path_within('/run/user2', '/run/user') == false
}

fn test_new_config_store_disk_cache_and_port_boundaries() {
	// Both disk_tier_limit_gb > 0 and disk_cache_mb > 0: explicit disk_cache_mb must be preserved
	// (kills `disk_cache_mb <= 0 && disk_tier_limit_gb > 0` -> `||`).
	s_both := new_config_store(RuntimeConfig{
		disk_tier_limit_gb: 4
		disk_cache_mb:      2048
	})
	assert s_both.snapshot().disk_cache_mb == 2048
	assert s_both.snapshot().disk_tier_limit_gb == 4

	// Only disk_tier_limit_gb > 0 derives disk_cache_mb = gb * 1024.
	s_gb_only := new_config_store(RuntimeConfig{
		disk_tier_limit_gb: 4
		disk_cache_mb:      0
	})
	assert s_gb_only.snapshot().disk_cache_mb == 4096

	// Port upper boundary 65535 must be accepted and 65536 rejected (kills `port > 65535` -> `>=`).
	validate_config(RuntimeConfig{
		port: 65535
	}) or { panic('port 65535 must be valid: ${err}') }
	validate_config(RuntimeConfig{
		port: 1
	}) or { panic('port 1 must be valid: ${err}') }

	mut rejected_hi := false
	validate_config(RuntimeConfig{
		port: 65536
	}) or { rejected_hi = true }
	assert rejected_hi

	mut rejected_lo := false
	validate_config(RuntimeConfig{
		port: 0
	}) or { rejected_lo = true }
	assert rejected_lo
}

fn test_config_json_schema_single_source_from_knob_descriptors() {
	schema := export_config_json_schema()
	assert schema == config_json_schema()
	assert schema.contains('https://json-schema.org/draft/2020-12/schema')
	assert schema.contains('"additionalProperties":false')
	assert schema.contains('"served_name":{"type":"string"')
	assert schema.contains('"api_key":{"type":"string"')
	assert schema.contains('"writeOnly":true')
	assert schema.contains('"chunk_size":{"type":"integer","minimum":64,"maximum":393216')
	assert schema.contains('"x-step":1')
	assert schema.contains('"x-max-ref":"max_seq_len"')
	assert schema.contains('"gs_mmap_enabled":{"type":"boolean"')
	assert schema.contains('"gdn_deltalog_window":{"type":"integer","minimum":0,"maximum":16,"enum":[0,8,16]')
	assert schema.contains('"x-off-values":["","0","off","false","no"]')

	decoded := json2.decode[json2.Any](schema) or { panic('schema JSON invalid: ${err}') }
	root := decoded.as_map()
	props := (root['properties'] or { panic('missing properties') }).as_map()
	descs := knob_descriptors()
	assert props.len == descs.len
	for name, _ in descs {
		assert name in props, 'missing knob `${name}` in exported JSON Schema'
	}
}

fn test_validate_config_answer_temp_bounds_and_finiteness() {
	// Inclusive valid boundaries: -1.0 (sentinel/unset) and 2.0.
	for ok_temp in [f32(-1.0), f32(0.0), f32(0.7), f32(2.0)] {
		validate_config(RuntimeConfig{
			answer_temp: ok_temp
		}) or { panic('answer_temp=${ok_temp} should be valid: ${err}') }
	}
	// Each side of `cfg.answer_temp < -1.0 || cfg.answer_temp > 2.0` plus NaN/Inf
	// must independently reject so mutating `||` -> `&&` is killed.
	for bad_temp in [f32(-1.01), f32(-2.0), f32(2.01), f32(3.0), f32(math.nan()), f32(math.inf(1)),
		f32(math.inf(-1))] {
		mut rejected := false
		mut msg := ''
		validate_config(RuntimeConfig{
			answer_temp: bad_temp
		}) or {
			rejected = true
			msg = err.msg()
		}
		assert rejected, 'answer_temp=${bad_temp} must be rejected'
		assert msg.contains('answer_temp'), 'unexpected error: ${msg}'
	}
}

fn test_new_config_store_prefill_fp4_and_mtp_draft_tokens_bounds() {
	// L0 config no longer reads EXL3_PREFILL_FP4 directly; main injects via set_prefill_fp4_disabled.
	mut s_fp4 := new_config_store(RuntimeConfig{ prefill_nvfp4_enabled: true })
	assert s_fp4.snapshot().prefill_nvfp4_enabled
	s_fp4.set_prefill_fp4_disabled(true)
	assert !s_fp4.snapshot().prefill_nvfp4_enabled
	s_fp4.set_knob('prefill_profile', 'low_latency') or { panic(err) }
	assert !s_fp4.snapshot().prefill_nvfp4_enabled
	s_fp4.set_prefill_fp4_disabled(false)
	s_fp4.set_knob('prefill_profile', 'balanced') or { panic(err) }
	assert s_fp4.snapshot().prefill_nvfp4_enabled

	// Pure L0 CIDR validation fallback rejects malformed CIDRs and honors injected validator.
	s_fp4.set_knob('allowed_cidrs', '10.0.0.0/8,2001:db8::/32,::ffff:192.0.2.1/128') or {
		panic('valid CIDR list rejected: ${err}')
	}
	mut bad_cidr := false
	s_fp4.set_knob('allowed_cidrs', 'not-a-cidr/99') or { bad_cidr = true }
	assert bad_cidr
	assert s_fp4.snapshot().allowed_cidrs == '10.0.0.0/8,2001:db8::/32,::ffff:192.0.2.1/128'
	s_fp4.set_cidr_validator(fn (csv string) ! {
		if csv == 'blocked/32' {
			return error('rejected by injected validator')
		}
	})
	mut injected_rejected := false
	s_fp4.set_knob('allowed_cidrs', 'blocked/32') or { injected_rejected = true }
	assert injected_rejected
	assert s_fp4.snapshot().allowed_cidrs == '10.0.0.0/8,2001:db8::/32,::ffff:192.0.2.1/128'

	// Preserve explicit mtp_draft_tokens == 0 (kills `<` -> `<=` mutant on line 248).
	s_zero := new_config_store(RuntimeConfig{
		mtp_draft_tokens: 0
		draft_tokens:     3
	}).snapshot()
	assert s_zero.mtp_draft_tokens == 0
	assert s_zero.draft_tokens == 3

	// Sentinel mtp_draft_tokens == -1 inherits draft_tokens.
	s_unset := new_config_store(RuntimeConfig{
		mtp_draft_tokens: -1
		draft_tokens:     3
	}).snapshot()
	assert s_unset.mtp_draft_tokens == 3
}

fn test_validate_config_sealkv_tail_pages_bounds() {
	// Inclusive endpoints 1 and 16 must pass (kills `> 16` -> `>= 16` on runtime_config.v:497).
	for ok_pages in [1, 16] {
		validate_config(RuntimeConfig{
			sealkv_tail_pages: ok_pages
		}) or { panic('expected sealkv_tail_pages=${ok_pages} to pass, got: ${err}') }
	}
	for bad_pages in [0, 17] {
		mut failed := false
		validate_config(RuntimeConfig{
			sealkv_tail_pages: bad_pages
		}) or { failed = true }
		assert failed, 'expected sealkv_tail_pages=${bad_pages} to fail validation'
	}
	assert RuntimeConfig{
		sealkv_tail_pages: 4
	}.kv_policy_config().sealkv_tail_pages == 4
}

fn test_set_startup_sysmem_budgets_persists_across_snapshot_and_reallocate() {
	mut s := new_config_store(RuntimeConfig{})
	assert s.current_epoch() == 0
	assert s.snapshot().sysmem_kv_mb == 32768
	assert s.snapshot().sysmem_recurrent_mb == 4096
	assert s.snapshot().sysmem_multimodal_mb == 2048

	updated := s.set_startup_sysmem_budgets(512, 128, 64)
	assert updated.sysmem_kv_mb == 512
	assert updated.sysmem_recurrent_mb == 128
	assert updated.sysmem_multimodal_mb == 64
	assert s.current_epoch() == 1

	snap := s.snapshot()
	assert snap.sysmem_kv_mb == 512
	assert snap.sysmem_recurrent_mb == 128
	assert snap.sysmem_multimodal_mb == 64

	// reallocate_capacity must preserve clamped startup sysmem budgets.
	realloc_cfg := s.reallocate_capacity(4, 32768, 131072) or { panic(err) }
	assert realloc_cfg.sysmem_kv_mb == 512
	assert realloc_cfg.sysmem_recurrent_mb == 128
	assert realloc_cfg.sysmem_multimodal_mb == 64

	// Negative values clamp to 0; embedding-only (0,0,0) persists and idempotent repeat keeps epoch.
	zeroed := s.set_startup_sysmem_budgets(-5, -10, -1)
	assert zeroed.sysmem_kv_mb == 0
	assert zeroed.sysmem_recurrent_mb == 0
	assert zeroed.sysmem_multimodal_mb == 0
	ep_after_zero := s.current_epoch()
	_ = s.set_startup_sysmem_budgets(0, 0, 0)
	assert s.current_epoch() == ep_after_zero
	assert s.snapshot().sysmem_kv_mb == 0
	assert s.snapshot().sysmem_recurrent_mb == 0
	assert s.snapshot().sysmem_multimodal_mb == 0

	// Upper bounds match validate_config so reallocate_capacity never fails later.
	capped := s.set_startup_sysmem_budgets(9_999_999, 9_999_999, 9_999_999)
	assert capped.sysmem_kv_mb == 2097152
	assert capped.sysmem_recurrent_mb == 524288
	assert capped.sysmem_multimodal_mb == 65536
	validate_config(capped) or { panic(err) }

	// Boundary checks for host_ram_reserve_mb (0..524288) and gpu_health_interval_s (1..3600).
	mut b_ok := RuntimeConfig{
		host_ram_reserve_mb:   524288
		gpu_health_interval_s: 1
	}
	validate_config(b_ok) or { panic(err) }
	b_ok.gpu_health_interval_s = 3600
	validate_config(b_ok) or { panic(err) }
	mut b_bad_res := b_ok
	b_bad_res.host_ram_reserve_mb = 524289
	if _ := validate_config(b_bad_res) {
		assert false, 'expected host_ram_reserve_mb=524289 to fail'
	}
	mut b_bad_low := b_ok
	b_bad_low.gpu_health_interval_s = 0
	if _ := validate_config(b_bad_low) {
		assert false, 'expected gpu_health_interval_s=0 to fail'
	}
	mut b_bad_high := b_ok
	b_bad_high.gpu_health_interval_s = 3601
	if _ := validate_config(b_bad_high) {
		assert false, 'expected gpu_health_interval_s=3601 to fail'
	}
}

fn test_validate_config_modes_and_prefill_yield_chunks() {
	for pm in ['mean', 'last'] {
		validate_config(RuntimeConfig{
			pooling_mode: pm
		}) or { panic('expected pooling_mode=${pm} to pass: ${err}') }
	}
	if _ := validate_config(RuntimeConfig{
		pooling_mode: 'max'
	}) {
		assert false, 'expected pooling_mode=max to fail'
	}

	for pwm in ['full', 'auto', 'eco'] {
		validate_config(RuntimeConfig{
			power_mode: pwm
		}) or { panic('expected power_mode=${pwm} to pass: ${err}') }
	}
	if _ := validate_config(RuntimeConfig{
		power_mode: 'turbo'
	}) {
		assert false, 'expected power_mode=turbo to fail'
	}

	for pyc in [0, 64] {
		validate_config(RuntimeConfig{
			prefill_yield_chunks: pyc
		}) or { panic('expected prefill_yield_chunks=${pyc} to pass: ${err}') }
	}
	for bad_pyc in [-1, 65] {
		if _ := validate_config(RuntimeConfig{
			prefill_yield_chunks: bad_pyc
		}) {
			assert false, 'expected prefill_yield_chunks=${bad_pyc} to fail'
		}
	}

	for pp in ['balanced', 'low_latency', 'throughput', 'eco'] {
		validate_config(RuntimeConfig{
			prefill_profile: pp
		}) or { panic('expected prefill_profile=${pp} to pass: ${err}') }
	}
	if _ := validate_config(RuntimeConfig{
		prefill_profile: 'turbo'
	}) {
		assert false, 'expected prefill_profile=turbo to fail'
	}
}

fn test_validate_config_sysmem_kv_mb_bounds() {
	for ok_mb in [0, 2097152] {
		validate_config(RuntimeConfig{
			sysmem_kv_mb: ok_mb
		}) or { panic('expected sysmem_kv_mb=${ok_mb} to pass: ${err}') }
	}
	for bad_mb in [-1, 2097153] {
		if _ := validate_config(RuntimeConfig{
			sysmem_kv_mb: bad_mb
		}) {
			assert false, 'expected sysmem_kv_mb=${bad_mb} to fail'
		}
	}
}

fn test_parse_gdn_deltalog_window_env_and_gdn_config_validation() {
	assert (parse_gdn_deltalog_window_env('') or { panic(err) }) == 16
	assert (parse_gdn_deltalog_window_env('  ') or { panic(err) }) == 16
	assert (parse_gdn_deltalog_window_env('0') or { panic(err) }) == 0
	assert (parse_gdn_deltalog_window_env('8') or { panic(err) }) == 8
	assert (parse_gdn_deltalog_window_env('16') or { panic(err) }) == 16
	for bad in ['4', '-8', '32', 'abc', '8x'] {
		if _ := parse_gdn_deltalog_window_env(bad) {
			assert false, 'expected parse_gdn_deltalog_window_env to reject ${bad}'
		}
	}
	mut cfg := RuntimeConfig{
		gdn_state_int8:      true
		gdn_deltalog_window: 8
	}
	validate_config(cfg) or { panic('expected valid gdn config: ${err}') }
	store := new_config_store(cfg)
	snap := store.snapshot()
	assert snap.gdn_state_int8 == true
	assert snap.gdn_deltalog_window == 8
	cfg.gdn_deltalog_window = 12
	if _ := validate_config(cfg) {
		assert false, 'expected validate_config to reject gdn_deltalog_window=12'
	}
}

fn test_hot_secret_knob_validation_guards() {
	// Empty/whitespace/control-char api_key must fail preserving prior value.
	mut s1 := new_config_store(RuntimeConfig{
		api_key:       'orig-api-key'
		metrics_token: 'orig-metrics-tok'
	})
	for bad_key in ['', '   ', 'bad\r\nkey', 'bad\nkey', 'badkey\r\n', 'bad\x00key', 'bad\x7fkey'] {
		mut rejected := false
		mut code := ''
		s1.set_knob('api_key', bad_key) or {
			rejected = true
			_, has_v, v := split_violation('${err}')
			assert has_v
			code = v.code
		}
		assert rejected, 'expected api_key rejection for ${bad_key.bytes()}'
		assert code in ['not_empty', 'no_ctrl_chars']
		assert s1.snapshot().api_key == 'orig-api-key'
	}
	// Control-char metrics_token fails preserving prior value even when api_key is set.
	for bad_tok in ['tok\r\n', 'tok\nval', 'tok\x00', 'tok\x7f'] {
		mut rejected := false
		s1.set_knob('metrics_token', bad_tok) or {
			rejected = true
			_, has_v, v := split_violation('${err}')
			assert has_v && v.code == 'no_ctrl_chars'
		}
		assert rejected, 'expected metrics_token ctrl rejection for ${bad_tok.bytes()}'
		assert s1.snapshot().metrics_token == 'orig-metrics-tok'
	}
	// Clearing metrics_token succeeds when api_key is set (falls back to master api_key).
	s1.set_knob('metrics_token', '') or { panic('clearing metrics_token with api_key set failed: ${err}') }
	assert s1.snapshot().metrics_token == ''
	// Valid rotation trims surrounding ASCII spaces and commits cleanly.
	s1.set_knob('api_key', '  rotated-api-key  ') or { panic(err) }
	s1.set_knob('metrics_token', '  rotated-metrics-tok  ') or { panic(err) }
	assert s1.snapshot().api_key == 'rotated-api-key'
	assert s1.snapshot().metrics_token == 'rotated-metrics-tok'

	// Clearing metrics_token when api_key is empty must fail closed preserving old token.
	mut s2 := new_config_store(RuntimeConfig{
		api_key:       ''
		metrics_token: 'keep-metrics-tok'
	})
	for empty_tok in ['', '   '] {
		mut rejected := false
		s2.set_knob('metrics_token', empty_tok) or {
			rejected = true
			_, has_v, v := split_violation('${err}')
			assert has_v && v.code == 'not_empty'
		}
		assert rejected
		assert s2.snapshot().metrics_token == 'keep-metrics-tok'
	}
}
