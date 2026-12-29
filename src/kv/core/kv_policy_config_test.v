// Scope: Behavioral coverage for KV attention/budget policy configs on PageTable.
// Targets: DuoAttnConfig, SnapKvConfig, PyramidKvConfig, AsymCacheConfig enabled gates and bounds.
// Invariants: Disabled configs are exact no-ops; enabled configs clamp invalid ratios and never return a budget below 1;
//             asymmetric tile alignment rounds RAM-floor reclaim batches up to the configured tile multiple.
module core

import config
import math

fn kvpc_ram_page(phash u64, payload_bytes int, last_access u64) ArchivedPage {
	return ArchivedPage{
		phash:        phash
		tier:         .ram
		was_sink:     false
		tok_count:    256
		last_access:  last_access
		stamp_cookie: 1
		stamp_version: 1
		byte_len:     payload_bytes
		data:         []u8{}
	}
}

fn test_kv_policy_configs_defaults_and_opt_out_noop() {
	mut pt := new_page_table(64, 256, false, true)
	defer {
		pt.close_pools()
	}

	// Safe retention policies are enabled by default; AsymCache stays opt-in
	// (measured cache-residency regression in test_asym_cache_* below).
	assert pt.duo_attn.enabled
	assert pt.snap_kv.enabled
	assert pt.pyramid_kv.enabled
	assert !pt.asym_cache.enabled

	defaults := config.RuntimeConfig{}
	assert defaults.duo_attn_enabled
	assert defaults.snap_kv_enabled
	assert defaults.pyramid_kv_enabled
	assert !defaults.asym_cache_enabled

	// Default budgets are bounded: seq=1000 => duo=637, snap=516 => 516.
	assert pt.effective_kv_budget(0) == 0
	for seq in [1, 31, 32, 33, 512, 1000, 4096] {
		b := pt.effective_kv_budget(seq)
		assert b >= 1 && b <= seq
	}
	assert pt.effective_kv_budget(1000) == 516
	// seq=10000 => duo=2887 < snap=5016; deep layer 47 budget = 1024.
	assert pt.effective_kv_budget(10000) == 2887
	assert pt.layer_kv_budget(0, 10000) == 2887
	assert pt.layer_kv_budget(47, 10000) == 1024
	// Default Duo retrieval heads on 4 heads: ratio 0.25 => 1 rotated head.
	assert pt.retrieval_head_count(0, 4) == 1
	assert pt.is_retrieval_head(0, 0, 4)
	assert !pt.is_retrieval_head(2, 3, 4)

	// Explicit opt-out restores the historical no-op behavior for each policy.
	pt.duo_attn.enabled = false
	pt.snap_kv.enabled = false
	pt.pyramid_kv.enabled = false
	pt.asym_cache = AsymCacheConfig{
		enabled:          false
		tile_align_pages: 4
	}
	// DuoAttn disabled: every head is retrieval and no budget cut is applied.
	assert pt.is_retrieval_head(0, 0, 8)
	assert pt.is_retrieval_head(7, 7, 8)
	assert pt.is_retrieval_head(3, 5, 0)
	for seq in [0, 1, 31, 32, 33, 512, 4096, 393216] {
		assert pt.retrieval_head_count(2, 8) == 8
		assert pt.effective_kv_budget(seq) == seq
	}
	for layer in [0, 5, 47] {
		assert pt.layer_kv_budget(layer, 4096) == 4096
	}

	// Pyramid disabled: layer_budget falls back to base_budget even if it is tiny.
	pt.pyramid_kv = PyramidKvConfig{
		enabled:     false
		num_layers:  5
		base_budget: 3
		top_ratio:   0.0
	}
	assert pt.layer_kv_budget(4, 4096) == 4096
	assert pt.pyramid_kv.layer_budget(4) == 3

	// AsymCache disabled: eviction alignment is an exact identity.
	assert pt.aligned_evict_pages(0) == 0
	assert pt.aligned_evict_pages(1) == 1
	assert pt.aligned_evict_pages(5) == 5
	assert pt.aligned_evict_pages(9) == 9

	// No RAM pages => RAM-floor guard never evicts.
	assert pt.enforce_os_ram_floor(0, 4096) == 0
}

fn test_duo_attn_config_enabled_head_rotation_bounds_and_budget() {
	mut pt := new_page_table(32, 256, false, true)
	pt.snap_kv.enabled = false
	pt.pyramid_kv.enabled = false
	pt.asym_cache.enabled = false
	defer {
		pt.close_pools()
	}

	// ratio=0.25 on 8 heads => 2 retrieval heads per layer, rotated by layer.
	pt.duo_attn = DuoAttnConfig{
		enabled:              true
		retrieval_head_ratio: 0.25
		sink_tokens:          32
		window_tokens:        64
	}
	assert pt.retrieval_head_count(0, 8) == 2
	assert pt.retrieval_head_count(1, 8) == 2
	// Layer 0: heads 0 and 1; layer 1: heads 7 and 0.
	assert pt.is_retrieval_head(0, 0, 8)
	assert pt.is_retrieval_head(0, 1, 8)
	assert !pt.is_retrieval_head(0, 2, 8)
	assert pt.is_retrieval_head(1, 7, 8)
	assert pt.is_retrieval_head(1, 0, 8)
	assert !pt.is_retrieval_head(1, 2, 8)

	// Tiny ratio still guarantees at least one retrieval head per layer.
	pt.duo_attn.retrieval_head_ratio = 0.01
	assert pt.retrieval_head_count(0, 4) == 1
	assert pt.retrieval_head_count(3, 4) == 1

	// ratio <= 0 => zero retrieval heads; ratio >= 1 => all heads retrieval.
	pt.duo_attn.retrieval_head_ratio = 0.0
	assert pt.retrieval_head_count(0, 8) == 0
	assert !pt.is_retrieval_head(0, 0, 8)
	pt.duo_attn.retrieval_head_ratio = -0.5
	assert pt.retrieval_head_count(0, 8) == 0
	pt.duo_attn.retrieval_head_ratio = 1.0
	assert pt.retrieval_head_count(0, 8) == 8
	pt.duo_attn.retrieval_head_ratio = 1.5
	assert pt.retrieval_head_count(0, 8) == 8
	assert pt.is_retrieval_head(0, 7, 8)

	// Budget oracle: r=0.5, stream_cap=96, seq=1000 => 1000*0.5 + 96*0.5 = 548.
	pt.duo_attn.retrieval_head_ratio = 0.5
	assert pt.effective_kv_budget(1000) == 548
	// seq smaller than stream_cap: r=0.5, seq=40 => 40*0.5 + 40*0.5 = 40.
	assert pt.effective_kv_budget(40) == 40
	// ratio > 1 clamps to 1 => full seq_len budget.
	pt.duo_attn.retrieval_head_ratio = 2.0
	assert pt.effective_kv_budget(1000) == 1000
	// ratio < 0 clamps to 0 => only stream_cap survives.
	pt.duo_attn.retrieval_head_ratio = -1.0
	assert pt.effective_kv_budget(1000) == 96
	// seq_len <= 0 short-circuits to 0.
	assert pt.effective_kv_budget(0) == 0
	assert pt.effective_kv_budget(-7) == 0
	// Degenerate zero sink+window clamps resulting budget to minimum 1.
	pt.duo_attn = DuoAttnConfig{
		enabled:              true
		retrieval_head_ratio: 0.0
		sink_tokens:          0
		window_tokens:        0
	}
	assert pt.effective_kv_budget(100) == 1
}

fn test_snap_kv_config_enabled_threshold_and_ratio_clamp() {
	mut pt := new_page_table(32, 256, false, true)
	pt.duo_attn.enabled = false
	pt.pyramid_kv.enabled = false
	pt.asym_cache.enabled = false
	defer {
		pt.close_pools()
	}

	// Explicit enabled=false leaves seq_len unchanged.
	pt.snap_kv = SnapKvConfig{
		enabled:    false
		obs_window: 32
		keep_ratio: 0.5
	}
	assert pt.effective_kv_budget(1000) == 1000

	pt.snap_kv.enabled = true
	// seq_len <= obs_window is untouched.
	assert pt.effective_kv_budget(32) == 32
	assert pt.effective_kv_budget(1) == 1
	// seq=33: kept_prefix=int(1*0.5)=0 => snap_budget=32.
	assert pt.effective_kv_budget(33) == 32
	// seq=100: kept_prefix=int(68*0.5)=34 => snap_budget=32+34=66.
	assert pt.effective_kv_budget(100) == 66
	// seq=1000: kept_prefix=int(968*0.5)=484 => 516.
	assert pt.effective_kv_budget(1000) == 516

	// keep_ratio < 0 clamps to 0 => budget is just obs_window.
	pt.snap_kv.keep_ratio = -0.25
	assert pt.effective_kv_budget(100) == 32
	// keep_ratio > 1 clamps to 1 => budget returns to seq_len.
	pt.snap_kv.keep_ratio = 1.5
	assert pt.effective_kv_budget(100) == 100

	// Snap + Duo budgets combine by minimum.
	pt.snap_kv = SnapKvConfig{
		enabled:    true
		obs_window: 100
		keep_ratio: 0.2
	}
	pt.duo_attn = DuoAttnConfig{
		enabled:              true
		retrieval_head_ratio: 0.5
		sink_tokens:          32
		window_tokens:        64
	}
	// duo=548, snap=100+900*0.2=280 => 280.
	assert pt.effective_kv_budget(1000) == 280
	// Raise snap above duo => duo wins.
	pt.snap_kv.keep_ratio = 0.9
	// snap = 100+900*0.9 = 910 > 548 => 548.
	assert pt.effective_kv_budget(1000) == 548

	// snap obs_window=0, keep=0.5, seq=1 => snap=0 clamped to 1.
	pt.duo_attn.enabled = false
	pt.snap_kv = SnapKvConfig{
		enabled:    true
		obs_window: 0
		keep_ratio: 0.5
	}
	assert pt.effective_kv_budget(1) == 1
}

fn test_pyramid_kv_config_enabled_layer_budget_taper_and_clamps() {
	// Disabled ignores geometry.
	py_off := PyramidKvConfig{
		enabled:     false
		num_layers:  8
		base_budget: 4096
		top_ratio:   0.1
	}
	for layer in [-1, 0, 3, 7, 9] {
		assert py_off.layer_budget(layer) == 4096
	}

	// num_layers <= 1 is degenerate and returns base_budget unchanged.
	py_one := PyramidKvConfig{
		enabled:     true
		num_layers:  1
		base_budget: 512
		top_ratio:   0.25
	}
	assert py_one.layer_budget(0) == 512
	assert py_one.layer_budget(5) == 512

	// Linear taper from base at layer 0 to base*top_ratio at last layer.
	py := PyramidKvConfig{
		enabled:     true
		num_layers:  5
		base_budget: 1000
		top_ratio:   0.2
	}
	assert py.layer_budget(0) == 1000
	assert py.layer_budget(1) == 800
	assert py.layer_budget(2) == 600
	assert py.layer_budget(3) == 400
	assert py.layer_budget(4) == 200
	// Out-of-range indices clamp to the nearest endpoint.
	assert py.layer_budget(-3) == 1000
	assert py.layer_budget(99) == 200
	// Monotonic non-increasing across the full taper.
	for l in 1 .. 5 {
		assert py.layer_budget(l) <= py.layer_budget(l - 1)
	}

	// top_ratio clamps to [0,1]; zero yields the minimum budget 1.
	py_zero := PyramidKvConfig{
		enabled:     true
		num_layers:  3
		base_budget: 100
		top_ratio:   -1.0
	}
	assert py_zero.layer_budget(0) == 100
	assert py_zero.layer_budget(1) == 50
	assert py_zero.layer_budget(2) == 1
	py_high := PyramidKvConfig{
		enabled:     true
		num_layers:  3
		base_budget: 100
		top_ratio:   5.0
	}
	assert py_high.layer_budget(0) == 100
	assert py_high.layer_budget(1) == 100
	assert py_high.layer_budget(2) == 100
	// base_budget=0 still returns the minimum floor of 1.
	py_small := PyramidKvConfig{
		enabled:     true
		num_layers:  2
		base_budget: 0
		top_ratio:   0.25
	}
	assert py_small.layer_budget(0) == 1
	assert py_small.layer_budget(1) == 1

	// PageTable.layer_kv_budget applies pyramid only when enabled and takes the min.
	mut pt := new_page_table(16, 256, false, true)
	pt.duo_attn.enabled = false
	pt.snap_kv.enabled = false
	pt.asym_cache.enabled = false
	defer {
		pt.close_pools()
	}
	pt.pyramid_kv = py
	assert pt.layer_kv_budget(0, 1000) == 1000
	assert pt.layer_kv_budget(4, 1000) == 200
	// Disabled pyramid does not cut the base budget even though layer taper is small.
	pt.pyramid_kv.enabled = false
	assert pt.layer_kv_budget(4, 1000) == 1000

	// Base budget capped by effective_kv_budget: snap gives 280; layer 0 min(400,280)=280,
	// layer 4 min(100,280)=100.
	pt.pyramid_kv = PyramidKvConfig{
		enabled:     true
		num_layers:  5
		base_budget: 400
		top_ratio:   0.25
	}
	pt.snap_kv = SnapKvConfig{
		enabled:    true
		obs_window: 100
		keep_ratio: 0.2
	}
	assert pt.layer_kv_budget(0, 1000) == 280
	assert pt.layer_kv_budget(4, 1000) == 100
}

fn test_asym_cache_config_enabled_alignment_and_ram_floor_batch() {
	// align_evict_count boundary matrix.
	ac_off := AsymCacheConfig{
		enabled:          false
		tile_align_pages: 4
	}
	for raw in [-9, -1, 0, 1, 2, 3, 4, 5, 8, 9] {
		expected := if raw <= 0 { 0 } else { raw }
		assert ac_off.align_evict_count(raw) == expected
	}
	ac := AsymCacheConfig{
		enabled:          true
		tile_align_pages: 4
	}
	assert ac.align_evict_count(-3) == 0
	assert ac.align_evict_count(0) == 0
	assert ac.align_evict_count(1) == 4
	assert ac.align_evict_count(2) == 4
	assert ac.align_evict_count(3) == 4
	assert ac.align_evict_count(4) == 4
	assert ac.align_evict_count(5) == 8
	assert ac.align_evict_count(8) == 8
	assert ac.align_evict_count(9) == 12
	// tile_align_pages <= 1 disables rounding even when enabled.
	ac_one := AsymCacheConfig{
		enabled:          true
		tile_align_pages: 1
	}
	assert ac_one.align_evict_count(5) == 5
	ac_zero := AsymCacheConfig{
		enabled:          true
		tile_align_pages: 0
	}
	assert ac_zero.align_evict_count(5) == 5
	ac_three := AsymCacheConfig{
		enabled:          true
		tile_align_pages: 3
	}
	assert ac_three.align_evict_count(1) == 3
	assert ac_three.align_evict_count(4) == 6

	// enforce_os_ram_floor end-to-end consumer: deficit of one 1024-byte page.
	// With asym enabled and tile=4 the reclaim loop must evict 4 pages (round-up);
	// with asym disabled it evicts exactly the 1 page needed for the deficit.
	mut off_pt := new_page_table(16, 256, false, true)
	defer {
		off_pt.close_pools()
	}
	for i in 0 .. 8 {
		h := u64(0x1000 + i)
		off_pt.ram_pages[h] = kvpc_ram_page(h, 1024, u64(100 + i))
		off_pt.ram_bytes_used += 1024
	}
	assert off_pt.ram_page_count() == 8
	assert off_pt.aligned_evict_pages(1) == 1
	ev_off := off_pt.enforce_os_ram_floor(1024, 2048)
	assert ev_off == 1
	assert off_pt.ram_page_count() == 7
	assert off_pt.ram_bytes_used == 7 * 1024

	mut on_pt := new_page_table(16, 256, false, true)
	defer {
		on_pt.close_pools()
	}
	for i in 0 .. 8 {
		h := u64(0x2000 + i)
		on_pt.ram_pages[h] = kvpc_ram_page(h, 1024, u64(100 + i))
		on_pt.ram_bytes_used += 1024
	}
	on_pt.asym_cache = AsymCacheConfig{
		enabled:          true
		tile_align_pages: 4
	}
	assert on_pt.aligned_evict_pages(1) == 4
	ev_on := on_pt.enforce_os_ram_floor(1024, 2048)
	assert ev_on == 4
	assert on_pt.ram_page_count() == 4
	assert on_pt.ram_bytes_used == 4 * 1024

	// Deficit already zero => no eviction even when tile alignment is enabled.
	assert on_pt.enforce_os_ram_floor(4096, 2048) == 0
	assert on_pt.ram_page_count() == 4
}

fn test_runtime_config_applies_kv_policy_knobs_to_page_table() {
	// Fresh PageTable construction applies RuntimeConfig defaults: the three
	// safe retention policies are enabled, AsymCache is opt-in, and all
	// parameter defaults match the documented policy structs.
	mut pt := new_page_table(32, 256, false, false)
	defer {
		pt.close_pools()
	}
	defaults := config.RuntimeConfig{}
	pt.apply_kv_policy_config(defaults)
	assert pt.duo_attn.enabled
	assert math.abs(f64(pt.duo_attn.retrieval_head_ratio) - 0.25) < 1e-6
	assert pt.duo_attn.sink_tokens == 4 && pt.duo_attn.window_tokens == 512
	assert pt.snap_kv.enabled && pt.snap_kv.obs_window == 32
	assert math.abs(f64(pt.snap_kv.keep_ratio) - 0.5) < 1e-6
	assert pt.pyramid_kv.enabled && pt.pyramid_kv.num_layers == 48
	assert pt.pyramid_kv.base_budget == 4096
	assert math.abs(f64(pt.pyramid_kv.top_ratio) - 0.25) < 1e-6
	assert !pt.asym_cache.enabled && pt.asym_cache.tile_align_pages == 4
	assert pt.effective_kv_budget(1000) == 516

	// ConfigStore is the runtime source of truth: hot knob updates flow through
	// apply_kv_policy_config into live PageTable policy state.
	mut store := config.new_config_store(config.RuntimeConfig{})
	store.update_knobs({
		'duo_attn_enabled':              'true'
		'duo_attn_retrieval_head_ratio': '0.5'
		'duo_attn_sink_tokens':          '32'
		'duo_attn_window_tokens':        '64'
		'snap_kv_enabled':               'true'
		'snap_kv_obs_window':            '100'
		'snap_kv_keep_ratio':            '0.2'
		'pyramid_kv_enabled':            'true'
		'pyramid_kv_num_layers':         '5'
		'pyramid_kv_base_budget':        '400'
		'pyramid_kv_top_ratio':          '0.25'
		'asym_cache_enabled':            'true'
		'asym_cache_tile_align_pages':   '4'
	}) or { panic('${err}') }
	snap := store.snapshot()
	pt.apply_kv_policy_config(snap)
	assert pt.duo_attn.enabled
	assert math.abs(f64(pt.duo_attn.retrieval_head_ratio) - 0.5) < 1e-6
	assert pt.duo_attn.sink_tokens == 32 && pt.duo_attn.window_tokens == 64
	assert pt.snap_kv.enabled && pt.snap_kv.obs_window == 100
	assert math.abs(f64(pt.snap_kv.keep_ratio) - 0.2) < 1e-6
	assert pt.pyramid_kv.enabled && pt.pyramid_kv.num_layers == 5
	assert pt.pyramid_kv.base_budget == 400
	assert math.abs(f64(pt.pyramid_kv.top_ratio) - 0.25) < 1e-6
	assert pt.asym_cache.enabled && pt.asym_cache.tile_align_pages == 4
	// Effective budget now follows the live config (duo=548, snap=280 => 280).
	assert pt.effective_kv_budget(1000) == 280
	assert pt.layer_kv_budget(4, 1000) == 100
	assert pt.aligned_evict_pages(3) == 4

	// Explicit opt-out of the three default-on policies through the hot store.
	store.set_knob('duo_attn_enabled', 'false') or { panic('${err}') }
	store.set_knob('snap_kv_enabled', 'false') or { panic('${err}') }
	store.set_knob('pyramid_kv_enabled', 'false') or { panic('${err}') }
	pt.apply_kv_policy_config(store.snapshot())
	assert !pt.duo_attn.enabled && !pt.snap_kv.enabled && !pt.pyramid_kv.enabled
	assert pt.is_retrieval_head(0, 0, 8)
	assert pt.effective_kv_budget(1000) == 1000
	assert pt.layer_kv_budget(4, 1000) == 1000
}

fn test_duo_retention_fraction_with_mask() {
	mut pt := new_page_table(64, 256, false, true)
	defer {
		pt.close_pools()
	}
	pt.duo_attn = DuoAttnConfig{
		enabled:              true
		retrieval_head_ratio: 0.25
		sink_tokens:          32
		window_tokens:        64
	}
	// Empty mask keeps configured DuoAttn ratio (0.25 on 4 heads).
	def_frac := pt.duo_retention_fraction_with_mask(0, 4, []u8{}) or { panic(err) }
	assert math.abs(def_frac - 0.25) < 1e-12

	// Explicit mask [1, 0, 1, 0] -> 2 retained tails / 4 KV heads = 0.5.
	masked_frac := pt.duo_retention_fraction_with_mask(0, 4, [u8(1), 0, 1, 0]) or { panic(err) }
	assert math.abs(masked_frac - 0.5) < 1e-12

	// Fail-closed validation: bad head count, length mismatch, flag > 1.
	mut bad_h := false
	_ = pt.duo_retention_fraction_with_mask(0, 0, []u8{}) or { bad_h = true; 0.0 }
	assert bad_h
	mut bad_len := false
	_ = pt.duo_retention_fraction_with_mask(0, 4, [u8(1), 0]) or { bad_len = true; 0.0 }
	assert bad_len
	mut bad_flag := false
	_ = pt.duo_retention_fraction_with_mask(0, 4, [u8(0), 2, 0, 1]) or { bad_flag = true; 0.0 }
	assert bad_flag
}
