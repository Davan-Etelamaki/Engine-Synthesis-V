// Scope: Validation and hot-apply behavior for runtime_config efficiency/feature flags.
// Targets: moe_conf_topk, factorspec_fast_forward, loop_cd_enabled, spec_tree_enabled, batch_spec_enabled, dflash_block2_enabled, dflash_mlp_fp8, async_attn_enabled, sparse_spec_enabled, photon_enabled, gdn_state_int8, moe_spec_budget, prefix_wait_ms, loop_passes.
// Invariants: audited defaults; numeric bounds reject out-of-range values while exact bounds pass; hot flags round-trip through store and JSON snapshot.
// Roofline: O(1) validation and descriptor lookups, no allocations beyond the snapshot string.
module config

fn test_feature_flag_defaults_match_audit() {
	cfg := RuntimeConfig{}
	assert cfg.moe_conf_topk == false
	assert cfg.factorspec_fast_forward == false
	assert cfg.loop_cd_enabled == false
	assert cfg.loop_passes == 1
	assert cfg.spec_tree_enabled == true
	assert cfg.batch_spec_enabled == false
	assert cfg.dflash_block2_enabled == true
	assert cfg.dflash_mlp_fp8 == true
	assert cfg.prefill_head_alias == true
	assert cfg.async_attn_enabled == false
	assert cfg.sparse_spec_enabled == false
	assert cfg.photon_enabled == false
	assert cfg.gdn_state_int8 == false
	assert cfg.moe_spec_budget == 0
	assert cfg.prefix_wait_ms == 0
	assert cfg.moe_conf_thresh > f32(0.91) && cfg.moe_conf_thresh < f32(0.93)
	validate_config(cfg) or { panic('default config should validate: ${err}') }
}

fn test_numeric_flag_bounds_positive_and_negative() {
	// moe_spec_budget: exact 0..512 accepted, outside rejected.
	for ok_budget in [0, 1, 256, 512] {
		cfg := RuntimeConfig{
			moe_spec_budget: ok_budget
		}
		validate_config(cfg) or { panic('moe_spec_budget=${ok_budget} should be valid: ${err}') }
	}
	for bad_budget in [-1, 513, 100000] {
		cfg := RuntimeConfig{
			moe_spec_budget: bad_budget
		}
		mut rejected := false
		mut msg := ''
		validate_config(cfg) or {
			rejected = true
			msg = err.msg()
		}
		assert rejected, 'moe_spec_budget=${bad_budget} must be rejected'
		assert msg.contains('moe_spec_budget')
	}

	// prefix_wait_ms: exact 0..5000 accepted, outside rejected.
	for ok_wait in [0, 1, 250, 5000] {
		cfg := RuntimeConfig{
			prefix_wait_ms: ok_wait
		}
		validate_config(cfg) or { panic('prefix_wait_ms=${ok_wait} should be valid: ${err}') }
	}
	for bad_wait in [-1, 5001, 999999] {
		cfg := RuntimeConfig{
			prefix_wait_ms: bad_wait
		}
		mut rejected := false
		mut msg := ''
		validate_config(cfg) or {
			rejected = true
			msg = err.msg()
		}
		assert rejected, 'prefix_wait_ms=${bad_wait} must be rejected'
		assert msg.contains('prefix_wait_ms')
	}

	// loop_passes: exact 1..4 accepted, 0/5 rejected.
	for ok_passes in [1, 2, 3, 4] {
		cfg := RuntimeConfig{
			loop_passes: ok_passes
		}
		validate_config(cfg) or { panic('loop_passes=${ok_passes} should be valid: ${err}') }
	}
	for bad_passes in [-1, 0, 5, 99] {
		cfg := RuntimeConfig{
			loop_passes: bad_passes
		}
		mut rejected := false
		mut msg := ''
		validate_config(cfg) or {
			rejected = true
			msg = err.msg()
		}
		assert rejected, 'loop_passes=${bad_passes} must be rejected'
		assert msg.contains('loop_passes')
	}

	// moe_conf_thresh: finite 0.0..1.0 accepted, out of range rejected.
	for ok_thresh in [f32(0.0), f32(0.5), f32(1.0)] {
		cfg := RuntimeConfig{
			moe_conf_thresh: ok_thresh
		}
		validate_config(cfg) or { panic('moe_conf_thresh=${ok_thresh} should be valid: ${err}') }
	}
	for bad_thresh in [f32(-0.01), f32(1.01)] {
		cfg := RuntimeConfig{
			moe_conf_thresh: bad_thresh
		}
		mut rejected := false
		mut msg := ''
		validate_config(cfg) or {
			rejected = true
			msg = err.msg()
		}
		assert rejected, 'moe_conf_thresh=${bad_thresh} must be rejected'
		assert msg.contains('moe_conf_thresh')
	}

	// loop_cd thresholds: finite 0.0..1.0 accepted, out of range rejected.
	for bad_delta in [f32(-0.01), f32(1.01)] {
		cfg := RuntimeConfig{
			loop_cd_delta_thresh: bad_delta
		}
		mut rejected := false
		mut msg := ''
		validate_config(cfg) or {
			rejected = true
			msg = err.msg()
		}
		assert rejected
		assert msg.contains('loop_cd_delta_thresh')
	}
	for bad_conf in [f32(-0.01), f32(1.01)] {
		cfg := RuntimeConfig{
			loop_cd_conf_thresh: bad_conf
		}
		mut rejected := false
		mut msg := ''
		validate_config(cfg) or {
			rejected = true
			msg = err.msg()
		}
		assert rejected
		assert msg.contains('loop_cd_conf_thresh')
	}
	ok_loop_cd := RuntimeConfig{
		loop_cd_delta_thresh: f32(0.0)
		loop_cd_conf_thresh:  f32(1.0)
	}
	validate_config(ok_loop_cd) or { panic('loop_cd threshold bounds should validate: ${err}') }

	// async_attn_max_splits: exact 0..128 accepted, outside rejected.
	for ok_splits in [0, 1, 128] {
		cfg := RuntimeConfig{
			async_attn_max_splits: ok_splits
		}
		validate_config(cfg) or { panic('async_attn_max_splits=${ok_splits}: ${err}') }
	}
	for bad_splits in [-1, 129] {
		cfg := RuntimeConfig{
			async_attn_max_splits: bad_splits
		}
		mut rejected := false
		mut msg := ''
		validate_config(cfg) or {
			rejected = true
			msg = err.msg()
		}
		assert rejected
		assert msg.contains('async_attn_max_splits')
	}
}

fn test_boolean_flags_hot_apply_roundtrip_and_json_snapshot() {
	flags := [
		'moe_conf_topk',
		'factorspec_fast_forward',
		'loop_cd_enabled',
		'spec_tree_enabled',
		'batch_spec_enabled',
		'dflash_block2_enabled',
		'dflash_mlp_fp8',
		'async_attn_enabled',
		'sparse_spec_enabled',
		'photon_enabled',
		'gdn_state_int8',
	]
	descs := knob_descriptors()
	mut store := new_config_store(RuntimeConfig{})
	for name in flags {
		assert name in descs, 'missing knob descriptor ${name}'
		assert descs[name].hot, '${name} should be hot-applicable'
		assert descs[name].typ == 'bool', '${name} should be bool'
	}
	// Flip every default false -> true and true -> false through hot apply.
	mut expected := map[string]bool{}
	for name in flags {
		before := store.snapshot().knob_json_value(name)
		assert before == 'false' || before == 'true'
		want := !(before == 'true')
		store.set_knob(name, if want { 'true' } else { 'false' }) or {
			panic('set_knob ${name} failed: ${err}')
		}
		assert store.snapshot().knob_json_value(name) == '${want}'
		expected[name] = want
	}
	snap := store.snapshot()
	for name in flags {
		assert snap.knob_json_value(name) == '${expected[name]}', 'snapshot mismatch for ${name}'
	}
	// Invalid boolean text is rejected and preserves the previous value.
	for name in ['moe_conf_topk', 'loop_cd_enabled', 'photon_enabled'] {
		prev := store.snapshot().knob_json_value(name)
		mut rejected := false
		store.set_knob(name, 'maybe') or { rejected = true }
		assert rejected, 'invalid boolean for ${name} must be rejected'
		assert store.snapshot().knob_json_value(name) == prev
	}
	// Numeric hot knobs round-trip at exact boundaries through set_knob.
	store.set_knob('moe_spec_budget', '512') or { panic(err) }
	assert store.snapshot().moe_spec_budget == 512
	assert store.snapshot().knob_json_value('moe_spec_budget') == '512'
	store.set_knob('prefix_wait_ms', '5000') or { panic(err) }
	assert store.snapshot().prefix_wait_ms == 5000
	store.set_knob('loop_passes', '4') or { panic(err) }
	assert store.snapshot().loop_passes == 4
	for name in ['moe_spec_budget', 'prefix_wait_ms', 'loop_passes'] {
		assert name in descs
		assert descs[name].hot
	}
}

fn test_numeric_hot_knobs_reject_out_of_range_values() {
	mut store := new_config_store(RuntimeConfig{})
	// Invalid values must be refused without mutating the stored snapshot.
	cases := [
		['moe_spec_budget', '-1'],
		['moe_spec_budget', '513'],
		['prefix_wait_ms', '-1'],
		['prefix_wait_ms', '5001'],
		['loop_passes', '0'],
		['loop_passes', '5'],
		['moe_spec_budget', 'not-a-number'],
	]
	for c in cases {
		name := c[0]
		val := c[1]
		before := store.snapshot()
		before_budget := before.moe_spec_budget
		before_wait := before.prefix_wait_ms
		before_passes := before.loop_passes
		mut rejected := false
		store.set_knob(name, val) or { rejected = true }
		assert rejected, 'set_knob(${name}, ${val}) must be rejected'
		after := store.snapshot()
		assert after.moe_spec_budget == before_budget
		assert after.prefix_wait_ms == before_wait
		assert after.loop_passes == before_passes
	}
	// Sanity: the store still applies valid values after rejected attempts.
	store.set_knob('moe_spec_budget', '17') or { panic(err) }
	store.set_knob('prefix_wait_ms', '125') or { panic(err) }
	store.set_knob('loop_passes', '2') or { panic(err) }
	snap := store.snapshot()
	assert snap.moe_spec_budget == 17
	assert snap.prefix_wait_ms == 125
	assert snap.loop_passes == 2
}
