// Scope: BraidKV multi-tier placement cost model, eviction penalties, and stream pool lifecycle.
// Targets: compute/bandwidth models, closed-form layout, EWMA decay, slab recycling, and O(1) RAM LRU.
// Invariants: budget optimality, zero double-copy recycling, and single-step penalty equivalence.
module core

import kv.alloc
import math

fn approx_eq(a f64, b f64, eps f64) bool {
	return math.abs(a - b) <= eps
}

fn test_braid_compute_model() {
	bw := default_braid_compute_model('blackwell_sm120')
	hp := default_braid_compute_model('hopper_sm90')
	ada := default_braid_compute_model('ada_sm89')
	def := default_braid_compute_model('unknown_gpu')

	assert bw.d > 0.0 && hp.d > 0.0 && ada.d > 0.0 && def.d > 0.0
	assert bw.predict_us(4096, 256) < ada.predict_us(4096, 256)

	// Exact Eq. 1 check: a*p*s + b*s^2 + c*s + d
	p := 2048
	s := 128
	expected := bw.a * f64(p) * f64(s) + bw.b * f64(s * s) + bw.c * f64(s) + bw.d
	assert approx_eq(bw.predict_us(p, s), expected, 1e-9)
	assert approx_eq(bw.predict_us(-10, -5), bw.d, 1e-9)
}

fn test_braid_tier_bandwidth_model() {
	mut ml := braid_bw_from_probe(7000.0, 60.0, 131072.0)
	assert ml.dram_load_us(0) == 0.0
	assert ml.ssd_load_us(0) == 0.0

	t_dram_4 := ml.dram_load_us(4)
	assert approx_eq(t_dram_4, 15.0 + (4.0 * 131072.0) / 32000.0, 1e-6)

	t_ssd_4 := ml.ssd_load_us(4)
	assert approx_eq(t_ssd_4, 60.0 + (4.0 * 131072.0) / 7000.0, 1e-6)

	// Eq. 4: max(T_dram(d + x), T_ssd(x))
	t_lay := ml.layout_load_us(10, 6, 4)
	expected_lay := math.max(ml.dram_load_us(10), ml.ssd_load_us(4))
	assert approx_eq(t_lay, expected_lay, 1e-9)

	// EWMA runtime calibration
	old_dram := ml.dram_bw_bytes_per_us
	ml.update_observed(.ram, 4, 15.0 + (4.0 * 131072.0) / 16000.0)
	assert ml.dram_bw_bytes_per_us < old_dram

	old_ssd := ml.ssd_bw_bytes_per_us
	ml.update_observed(.disk, 4, 60.0 + (4.0 * 131072.0) / 14000.0)
	assert ml.ssd_bw_bytes_per_us > old_ssd

	// VRAM observation is a no-op
	dram_snap := ml.dram_bw_bytes_per_us
	ssd_snap := ml.ssd_bw_bytes_per_us
	ml.update_observed(.vram, 4, 10.0)
	assert ml.dram_bw_bytes_per_us == dram_snap
	assert ml.ssd_bw_bytes_per_us == ssd_snap

	// Out-of-range ewma_alpha (> 1.0 or <= 0.0) must fall back to 0.2 (kills && -> || mutation).
	mut ml_hi := braid_bw_from_probe(7000.0, 60.0, 131072.0)
	ml_hi.ewma_alpha = 2.0
	mut ml_def := braid_bw_from_probe(7000.0, 60.0, 131072.0)
	ml_def.ewma_alpha = 0.2
	obs_elapsed := 15.0 + (4.0 * 131072.0) / 16000.0
	ml_hi.update_observed(.ram, 4, obs_elapsed)
	ml_def.update_observed(.ram, 4, obs_elapsed)
	assert approx_eq(ml_hi.dram_bw_bytes_per_us, ml_def.dram_bw_bytes_per_us, 1e-9)

	mut ml_lo := braid_bw_from_probe(7000.0, 60.0, 131072.0)
	ml_lo.ewma_alpha = -0.5
	ml_lo.update_observed(.ram, 4, obs_elapsed)
	assert approx_eq(ml_lo.dram_bw_bytes_per_us, ml_def.dram_bw_bytes_per_us, 1e-9)

	// Zero bytes_per_block must yield 0 offloaded blocks (kills > -> >= mutation on bytes_per_block).
	ml_zero := BraidTierBandwidthModel{
		bytes_per_block: 0.0
		dram_bw_bytes_per_us: 32000.0
		dram_alpha_us: 15.0
		ssd_bw_bytes_per_us: 7000.0
		ssd_alpha_us: 60.0
	}
	mc_z := default_braid_compute_model('ada_sm89')
	dist_z := [SuffixBucket{ rep_tokens: 128, prob: 1.0 }]
	lay_z := plan_braid_initial_layout(4096, 16, dist_z, 0.9, mc_z, &ml_zero)
	assert lay_z.dram_blocks == 0 && lay_z.ssd_blocks == 0
}

fn test_tool_demand_predictor() {
	mut pred := new_tool_demand_predictor(64)
	// Observe single tool, shell specialization, and combo
	pred.observe_turn('read_file', 130)
	pred.observe_turn('read_file', 140)
	pred.observe_turn('read_file', 260)
	pred.observe_turn('shell:git status', 70)
	pred.observe_turn('shell:git diff', 80)
	pred.observe_turn('grep+read_file', 400)

	// Seen single tool
	d_read := pred.predict_distribution(['read_file'])
	assert d_read.len == 2
	assert approx_eq(d_read[0].prob + d_read[1].prob, 1.0, 1e-9)

	// Shell specialization & fallback to generic shell
	d_git := pred.predict_distribution(['shell:git log'])
	assert d_git.len == 1
	assert d_git[0].rep_tokens == 96 // bucket 1 -> 64 + 32

	d_pytest := pred.predict_distribution(['shell:pytest -q'])
	assert d_pytest.len == 1
	assert d_pytest[0].rep_tokens == 96 // falls back to 'shell'

	// Unseen single tool falls back to pooled global histogram
	d_unseen := pred.predict_distribution(['web_search'])
	assert d_unseen.len >= 3

	// Seen combo (order-independent)
	d_combo := pred.predict_distribution(['read_file', 'grep'])
	assert d_combo.len == 1
	assert d_combo[0].rep_tokens == 6 * 64 + 32

	// Unseen multi-call combo convolves individual tool distributions
	d_cold_combo := pred.predict_distribution(['read_file', 'shell:git'])
	assert d_cold_combo.len >= 1
	mut sum_p := 0.0
	for b in d_cold_combo {
		sum_p += b.prob
		assert b.rep_tokens >= 200
	}
	assert approx_eq(sum_p, 1.0, 1e-9)

	// Eq. 2 budget prediction
	mc := default_braid_compute_model('blackwell_sm120')
	budget, s_star := pred.predict_budget_us(4096, ['read_file'], 0.8, mc)
	assert s_star == d_read[0].rep_tokens
	assert approx_eq(budget, mc.predict_us(4096, s_star), 1e-9)
}

fn test_layout_stall_and_eviction_penalties() {
	mc := default_braid_compute_model('ada_sm89')
	ml := braid_bw_from_probe(5000.0, 50.0, 131072.0)
	dist := [
		SuffixBucket{rep_tokens: 128, prob: 0.4},
		SuffixBucket{rep_tokens: 256, prob: 0.6},
	]

	layout := plan_braid_initial_layout(4096, 64, dist, 0.9, mc, &ml)
	assert layout.hbm_blocks + layout.dram_blocks + layout.ssd_blocks == 64
	assert layout.ssd_blocks > 0
	assert layout.dram_blocks > 0
	assert ml.layout_load_us(layout.hbm_blocks, layout.dram_blocks, layout.ssd_blocks) <= layout.budget_us

	// Expected stall at planned layout should be small / non-negative
	stall0 := braid_expected_stall_us(4096, layout, dist, mc, &ml)
	assert stall0 >= 0.0

	// Algorithm 2 penalties
	penalties := compute_braid_eviction_penalties(4096, layout, dist, mc, &ml)
	assert penalties.len == 64
	// SSD blocks have 0 eviction penalty (already lowest tier)
	for i := layout.hbm_blocks + layout.dram_blocks; i < 64; i++ {
		assert penalties[i] == 0.0
	}
	// If HBM blocks exist, evicting them into DRAM beyond budget incurs non-negative penalty
	if layout.hbm_blocks > 0 {
		assert penalties[0] >= 0.0
	}
}

fn test_braid_kv_manager() {
	mc := default_braid_compute_model('hopper_sm90')
	ml := braid_bw_from_probe(6000.0, 50.0, 131072.0)
	mut mgr := new_braid_kv_manager(mc, ml)

	mgr.predictor.observe_turn('short_tool', 64)
	mgr.predictor.observe_turn('long_tool', 512)

	// Register requests so both have HBM and DRAM blocks
	l1 := mgr.register_request('req_short', 4096, 200, ['short_tool'], 0.9)
	l2 := mgr.register_request('req_long', 4096, 200, ['long_tool'], 0.9)
	assert l1.hbm_blocks > l2.hbm_blocks

	mgr.touch_request('req_short')
	assert mgr.requests['req_short'].last_access > mgr.requests['req_long'].last_access

	// Select eviction from VRAM -> RAM
	cand := mgr.select_eviction(.vram) or { panic('expected vram eviction candidate') }
	assert cand.from_tier == .vram
	assert cand.to_tier == .ram
	assert cand.penalty_us >= 0.0

	// Select eviction from RAM -> DISK
	cand_ram := mgr.select_eviction(.ram) or { panic('expected ram eviction candidate') }
	assert cand_ram.from_tier == .ram
	assert cand_ram.to_tier == .disk

	// Disk eviction returns none
	assert mgr.select_eviction(.disk) == none

	// LRU safety valve: below 95% does nothing
	assert mgr.check_lru_safety_valve(90, 100).len == 0

	// Add more requests to test 10% oldest eviction at >= 95%
	for i := 0; i < 8; i++ {
		mgr.register_request('req_extra_${i}', 2048, 32, ['short_tool'], 0.9)
	}
	evicted := mgr.check_lru_safety_valve(96, 100)
	assert evicted.len == 1
	assert evicted[0] == 'req_long' // oldest since req_short was touched

	// Overlapped swap slots plan
	plan := mgr.plan_overlapped_swap_slots(24, 20)
	assert plan.hbm_reserve_blocks == 16
	assert plan.evict_hbm_blocks == 20 // usable_free = 20 - 16 = 4, need 24 -> evict 20
	assert plan.can_overlap_zero_replica
	assert plan.streams == 3
}

fn test_closed_form_initial_layout_and_reserve() {
	mc := default_braid_compute_model('blackwell_sm120')
	ml := braid_bw_from_probe_for_gpu('blackwell_sm120', 6000.0, 50.0, 131072.0)
	assert ml.dram_bw_bytes_per_us == 64000.0
	assert default_dram_bw_for_gpu('hopper_sm90') == 64000.0
	assert default_dram_bw_for_gpu('ada_sm89') == 32000.0
	assert default_dram_bw_for_gpu('ampere_sm87') == 204800.0
	assert default_dram_bw_for_gpu('uma_shared') == 204800.0

	dist := [SuffixBucket{rep_tokens: 256, prob: 1.0}]
	n := 128
	layout := plan_braid_initial_layout(4096, n, dist, 0.9, mc, &ml)
	assert layout.hbm_blocks + layout.dram_blocks + layout.ssd_blocks == n
	assert ml.layout_load_us(layout.hbm_blocks, layout.dram_blocks, layout.ssd_blocks) <= layout.budget_us
	// Verify optimality: one more SSD block or one more DRAM block exceeds budget (if not already at n)
	if layout.ssd_blocks < n {
		assert ml.layout_load_us(n - layout.ssd_blocks - 1, 0, layout.ssd_blocks + 1) > layout.budget_us
	}
	if layout.hbm_blocks > 0 {
		assert ml.layout_load_us(layout.hbm_blocks - 1, layout.dram_blocks + 1, layout.ssd_blocks) > layout.budget_us
	}

	// Reserve floor enforcement with exact tier conservation
	res_layout := plan_braid_initial_layout_reserved(4096, 20, 16, dist, 0.9, mc, &ml)
	assert res_layout.hbm_blocks + res_layout.dram_blocks + res_layout.ssd_blocks == 20
	assert res_layout.hbm_blocks >= 16
}

fn test_unregister_promote_and_shared_ref_penalty() {
	mc := default_braid_compute_model('ada_sm89')
	ml := braid_bw_from_probe(5000.0, 50.0, 131072.0)
	mut mgr := new_braid_kv_manager(mc, ml)
	mgr.predictor.observe_turn('tool_a', 128)

	l1 := mgr.register_request('shared_req', 4096, 500, ['tool_a'], 0.9)
	l2 := mgr.register_request('private_req', 4096, 500, ['tool_a'], 0.9)
	assert mgr.total_hbm_blocks == l1.hbm_blocks + l2.hbm_blocks
	assert mgr.total_dram_blocks == l1.dram_blocks + l2.dram_blocks
	assert mgr.total_ssd_blocks == l1.ssd_blocks + l2.ssd_blocks

	// Make shared_req older so tie-break would pick it, but give it shared_ref_count = 4
	mgr.touch_request('private_req')
	mgr.requests['shared_req'].shared_ref_count = 4
	cand := mgr.select_eviction(.vram) or { panic('expected vram eviction') }
	assert cand.req_id == 'private_req'

	// Promote blocks back from DRAM then SSD into HBM
	before_hbm := mgr.requests['private_req'].layout.hbm_blocks
	offloaded := mgr.requests['private_req'].layout.dram_blocks + mgr.requests['private_req'].layout.ssd_blocks
	promoted := mgr.promote_request('private_req', offloaded)
	assert promoted == offloaded
	assert mgr.requests['private_req'].layout.hbm_blocks == before_hbm + offloaded
	assert mgr.requests['private_req'].layout.dram_blocks == 0
	assert mgr.requests['private_req'].layout.ssd_blocks == 0
	assert mgr.total_hbm_blocks == mgr.requests['shared_req'].layout.hbm_blocks +
		mgr.requests['private_req'].layout.hbm_blocks

	// Unregister decrements tier totals cleanly
	assert mgr.unregister_request('shared_req')
	assert !mgr.unregister_request('shared_req')
	assert mgr.total_hbm_blocks == mgr.requests['private_req'].layout.hbm_blocks
	assert mgr.total_dram_blocks == 0
	assert mgr.total_ssd_blocks == 0
}

fn test_ewma_decay_and_small_transfer_guard() {
	// EWMA histogram decay shifts distribution toward newer observations
	mut pred := new_tool_demand_predictor(64)
	for _ in 0 .. 10 {
		pred.observe_turn('shift_tool', 64)
	}
	for _ in 0 .. 80 {
		pred.observe_turn('shift_tool', 512)
	}
	dist := pred.predict_distribution(['shift_tool'])
	mut prob_new := 0.0
	for b in dist {
		if b.rep_tokens >= 512 {
			prob_new += b.prob
		}
	}
	assert prob_new > 0.90

	// Small-transfer guard: elapsed_us <= alpha_us updates alpha_us gently, no BW spike
	mut ml := braid_bw_from_probe(5000.0, 60.0, 131072.0)
	dram_bw_before := ml.dram_bw_bytes_per_us
	dram_alpha_before := ml.dram_alpha_us
	ml.update_observed(.ram, 1, 5.0)
	assert ml.dram_bw_bytes_per_us == dram_bw_before
	assert ml.dram_alpha_us < dram_alpha_before && ml.dram_alpha_us > 5.0

	ssd_bw_before := ml.ssd_bw_bytes_per_us
	ssd_alpha_before := ml.ssd_alpha_us
	ml.update_observed(.disk, 1, 20.0)
	assert ml.ssd_bw_bytes_per_us == ssd_bw_before
	assert ml.ssd_alpha_us < ssd_alpha_before && ml.ssd_alpha_us > 20.0
}

fn test_host_kv_stream_pool_slab_recycling() {
	mut pool := alloc.new_host_kv_stream_pool(4, 4)
	defer {
		pool.free_all()
	}
	page_a := []u8{len: 4096, init: u8(0xAA)}
	page_b := []u8{len: 4096, init: u8(0xBB)}
	pool.put_page(1, 0, page_a) or { panic(err) }
	assert pool.used_host_bytes == 4096
	assert pool.slabs.len == 1
	slab_used_after_first := pool.slabs[0].used

	assert pool.remove_page(1, 0)
	assert pool.used_host_bytes == 0
	assert pool.free_slots.len == 1

	// Putting a same-size (or smaller) page reuses the recycled slot without bumping slab.used
	pool.put_page(2, 0, page_b) or { panic(err) }
	assert pool.free_slots.len == 0
	assert pool.used_host_bytes == 4096
	assert pool.slabs[0].used == slab_used_after_first
	got := pool.get_page(2, 0) or { panic(err) }
	assert got.len == 4096 && got[0] == u8(0xBB) && got[4095] == u8(0xBB)
}

fn test_braid_single_step_eviction_penalty_equivalence() {
	mc := default_braid_compute_model('ada_sm89')
	ml := braid_bw_from_probe(5000.0, 50.0, 131072.0)
	dist := [
		SuffixBucket{rep_tokens: 64, prob: 0.25},
		SuffixBucket{rep_tokens: 192, prob: 0.50},
		SuffixBucket{rep_tokens: 384, prob: 0.25},
	]
	layout := plan_braid_initial_layout_reserved(4096, 256, 16, dist, 0.9, mc, &ml)
	assert layout.hbm_blocks > 0 && layout.dram_blocks > 0

	entry := BraidRequestEntry{
		req_id:      'eq_req'
		prefix_toks: 4096
		layout:      layout
		dist:        dist
	}
	full_pen := compute_braid_eviction_penalties(4096, layout, dist, mc, &ml)

	// Next VRAM -> RAM eviction is tail HBM block at index h - 1
	step_vram := braid_single_step_eviction_penalty(&entry, .vram, mc, &ml)
	assert approx_eq(step_vram, full_pen[layout.hbm_blocks - 1], 1e-12)

	// Next RAM -> DISK eviction is tail DRAM block at index h + d - 1
	step_ram := braid_single_step_eviction_penalty(&entry, .ram, mc, &ml)
	assert approx_eq(step_ram, full_pen[layout.hbm_blocks + layout.dram_blocks - 1], 1e-12)

	// Disk eviction has 0 penalty
	assert braid_single_step_eviction_penalty(&entry, .disk, mc, &ml) == 0.0

	// Single HBM block case: index 0 matches compute_braid_eviction_penalties()[0]
	one_hbm := BraidLayout{
		hbm_blocks:  1
		dram_blocks: layout.dram_blocks
		ssd_blocks:  layout.ssd_blocks
		budget_us:   layout.budget_us
		s_star:      layout.s_star
	}
	entry_one := BraidRequestEntry{
		req_id:      'eq_one'
		prefix_toks: 4096
		layout:      one_hbm
		dist:        dist
	}
	full_one := compute_braid_eviction_penalties(4096, one_hbm, dist, mc, &ml)
	assert approx_eq(braid_single_step_eviction_penalty(&entry_one, .vram, mc, &ml), full_one[0], 1e-12)
}

fn test_pagetable_o1_ram_lru_and_zero_double_copy() {
	mut pt := new_page_table(16, 256, false, false)
	defer {
		pt.close_pools()
	}
	pt.configure_host_kv(1024, 4)
	// Override byte budget to 10 KiB so storing three 4 KiB pages evicts the true LRU page
	pt.max_ram_bytes = 10 * 1024

	p1 := []u8{len: 4096, init: u8(0x11)}
	p2 := []u8{len: 4096, init: u8(0x22)}
	p3 := []u8{len: 4096, init: u8(0x33)}

	pt.store_offloaded_prefix_page(101, p1) or { panic(err) }
	pt.store_offloaded_prefix_page(202, p2) or { panic(err) }

	// Zero double-copy: bytes live in host_kv_pool, ArchivedPage.data is empty, byte_len == 4096
	assert pt.ram_pages[101].data.len == 0
	assert pt.ram_pages[101].byte_len == 4096
	assert pt.ram_pages[202].data.len == 0
	assert pt.ram_pages[202].byte_len == 4096
	assert pt.ram_bytes_used == 8192
	assert pt.ram_lru_len == 2
	assert pt.ram_lru_head == 101
	assert pt.ram_lru_tail == 202

	// Touch 101 via batch load -> moves 101 to tail without duplicating list entries
	res, ram_hits, disk_hits := pt.load_offloaded_prefix_pages_batch([u64(101)])
	assert ram_hits == 1 && disk_hits == 0
	assert res[0].len == 4096 && res[0][0] == u8(0x11)
	assert pt.ram_lru_len == 2
	assert pt.ram_lru_head == 202
	assert pt.ram_lru_tail == 101

	// Storing 303 exceeds 10 KiB -> evicts true LRU head (202), keeps 101 and 303
	pt.store_offloaded_prefix_page(303, p3) or { panic(err) }
	assert 202 !in pt.ram_pages
	assert 101 in pt.ram_pages
	assert 303 in pt.ram_pages
	assert pt.ram_lru_len == 2
	assert pt.ram_lru_head == 101
	assert pt.ram_lru_tail == 303
	assert pt.ram_bytes_used == 8192

	// Loading 303 returns exact bytes from host_kv_pool
	got3, from_disk := pt.load_offloaded_prefix_page(303) or { panic(err) }
	assert !from_disk
	assert got3.len == 4096 && got3[0] == u8(0x33) && got3[4095] == u8(0x33)
}

fn test_cached_scalar_eviction_penalties_across_lifecycle() {
	mc := default_braid_compute_model('ada_sm89')
	ml := braid_bw_from_probe(5000.0, 50.0, 131072.0)
	mut mgr := new_braid_kv_manager(mc, ml)

	mgr.predictor.observe_turn('short_t', 64)
	mgr.predictor.observe_turn('long_t', 320)

	// 1. After register_request, cached next_vram_pen / next_ram_pen match single-step computation
	_ = mgr.register_request('r1', 4096, 256, ['short_t'], 0.9)
	_ = mgr.register_request('r2', 4096, 256, ['long_t'], 0.9)

	for rid in ['r1', 'r2'] {
		e := mgr.requests[rid]
		assert approx_eq(e.next_vram_pen, braid_single_step_eviction_penalty(&e, .vram, mc, &ml), 1e-12)
		assert approx_eq(e.next_ram_pen, braid_single_step_eviction_penalty(&e, .ram, mc, &ml), 1e-12)
	}

	// 2. Consecutive evictions from VRAM and RAM return exact cached penalty and refresh cache
	for _ in 0 .. 4 {
		mut exp_vram := map[string]f64{}
		for rid in ['r1', 'r2'] {
			e := mgr.requests[rid]
			exp_vram[rid] = braid_single_step_eviction_penalty(&e, .vram, mc, &ml)
		}
		cand_v := mgr.select_eviction(.vram) or { panic('expected vram eviction') }
		assert approx_eq(cand_v.penalty_us, exp_vram[cand_v.req_id], 1e-12)
		ev_after := mgr.requests[cand_v.req_id]
		assert approx_eq(ev_after.next_vram_pen, braid_single_step_eviction_penalty(&ev_after, .vram, mc, &ml), 1e-12)
		assert approx_eq(ev_after.next_ram_pen, braid_single_step_eviction_penalty(&ev_after, .ram, mc, &ml), 1e-12)

		mut exp_ram := map[string]f64{}
		for rid in ['r1', 'r2'] {
			e := mgr.requests[rid]
			exp_ram[rid] = braid_single_step_eviction_penalty(&e, .ram, mc, &ml)
		}
		cand_r := mgr.select_eviction(.ram) or { panic('expected ram eviction') }
		assert approx_eq(cand_r.penalty_us, exp_ram[cand_r.req_id], 1e-12)
		er_after := mgr.requests[cand_r.req_id]
		assert approx_eq(er_after.next_vram_pen, braid_single_step_eviction_penalty(&er_after, .vram, mc, &ml), 1e-12)
		assert approx_eq(er_after.next_ram_pen, braid_single_step_eviction_penalty(&er_after, .ram, mc, &ml), 1e-12)
	}

	// 3. After promote_request, cached penalties refresh and select_eviction uses the updated value
	promoted := mgr.promote_request('r1', 16)
	assert promoted > 0
	e1_prom := mgr.requests['r1']
	assert approx_eq(e1_prom.next_vram_pen, braid_single_step_eviction_penalty(&e1_prom, .vram, mc, &ml), 1e-12)
	assert approx_eq(e1_prom.next_ram_pen, braid_single_step_eviction_penalty(&e1_prom, .ram, mc, &ml), 1e-12)

	mut exp_post := map[string]f64{}
	for rid in ['r1', 'r2'] {
		e := mgr.requests[rid]
		exp_post[rid] = braid_single_step_eviction_penalty(&e, .vram, mc, &ml)
	}
	cand_post := mgr.select_eviction(.vram) or { panic('expected post-promote vram eviction') }
	assert approx_eq(cand_post.penalty_us, exp_post[cand_post.req_id], 1e-12)
}
