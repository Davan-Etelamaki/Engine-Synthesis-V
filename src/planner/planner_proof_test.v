// Scope: Memory and bucket planner invariants for GPU VRAM arenas and host meminfo sizing.
// Targets: recommend_buckets, plan_host_memory_from_meminfo, roofline accounting, and validate_plan.
// Invariants: monotonic buckets, exact accounting conservation, and hard rejection of oversized plans.
module planner

import config
import math

fn test_recommend_buckets_invariants() {
	b_small := recommend_buckets(4, 3)
	assert b_small == [8, 32, 64]

	b_med := recommend_buckets(16, 7)
	// max_rows = 16 * 8 = 128 -> [8, 32, 64, 128]
	assert b_med == [8, 32, 64, 128]

	b_non_pow2 := recommend_buckets(30, 5)
	// max_rows = 30 * 6 = 180 -> [8, 32, 64, 128, 180]
	assert b_non_pow2 == [8, 32, 64, 128, 180]
	for i := 1; i < b_non_pow2.len; i++ {
		assert b_non_pow2[i] > b_non_pow2[i - 1]
	}
	assert b_non_pow2[b_non_pow2.len - 1] >= 180
}

fn test_plan_host_memory_from_meminfo_invariants() {
	// 64 GiB MemAvailable, 10 GiB Cached
	meminfo := 'MemTotal:       134217728 kB\nMemAvailable:   67108864 kB\nCached:         10485760 kB\n'
	// PLE file 20 GiB > Cached 10 GiB -> ple_cached_gib clamped to 10.0 GiB
	p1 := plan_host_memory_from_meminfo(meminfo, 96.0, u64(20) << 30)
	assert math.abs(p1.mem_available_gib - 64.0) < 1e-6
	assert math.abs(p1.ple_cached_gib - 10.0) < 1e-6
	assert math.abs(p1.effective_avail_gib - 54.0) < 1e-6
	assert !p1.recommend_low_ram_offload
	assert p1.recommended_prefill_rows == 8192

	// Low RAM case: 40 GiB available, 5 GiB cached, 4 GiB PLE -> effective 36 GiB < 42 GiB
	meminfo_low := 'MemAvailable:   41943040 kB\nCached:         5242880 kB\n'
	p2 := plan_host_memory_from_meminfo(meminfo_low, 24.0, u64(4) << 30)
	assert math.abs(p2.ple_cached_gib - 4.0) < 1e-6
	assert math.abs(p2.effective_avail_gib - 36.0) < 1e-6
	assert p2.recommend_low_ram_offload
	assert p2.recommended_prefill_rows == 4096

	// Floor at 0.0 when cached > available
	meminfo_edge := 'MemAvailable:   1048576 kB\nCached:         4194304 kB\n'
	p3 := plan_host_memory_from_meminfo(meminfo_edge, 48.0, u64(4) << 30)
	assert p3.effective_avail_gib == 0.0
	assert p3.recommend_low_ram_offload
	assert p3.recommended_prefill_rows == 8192
}

fn test_compute_plan_accounting_and_roofline_invariants() {
	cfg := config.RuntimeConfig{
		model_dir: ''
		max_batch_size: 4
		contexts: 4
		max_seq_len: 131072
		page_size: 256
		kv_codec: 'nvfp4'
		sealkv_enabled: true
		gdn_staged: true
		prefill_head_alias: false
		vram_reserve_gib: 6.0
		mtp_draft_tokens: 3
	}
	rep := compute_plan(cfg, 96.0, 1792.0)
	assert !rep.from_manifest
	sum := rep.weights_gib + rep.kv_pool_gib + rep.recurrent_gib + rep.staging_gib + rep.reserve_gib
	assert math.abs(rep.total_needed_gib - sum) < 1e-9
	assert math.abs(rep.spare_gib - (rep.card_gib - rep.total_needed_gib)) < 1e-9
	assert rep.fits == (rep.spare_gib >= 0.0)
	assert rep.roofline_0k_tps >= rep.roofline_64k_tps
	assert rep.roofline_64k_tps >= rep.roofline_max_tps
	assert rep.total_kv_pages == int(rep.total_context_tokens / 256)
	assert rep.staging_gib > 0.0
	assert rep.recurrent_gib > 0.0

	// prefill_head_alias reduces staging strictly by omitting the head staging buffer
	mut cfg_alias := cfg
	cfg_alias.prefill_head_alias = true
	rep_alias := compute_plan(cfg_alias, 96.0, 1792.0)
	assert rep_alias.staging_gib < rep.staging_gib

	// unstaged GDN reduces recurrent and staging footprint strictly
	mut cfg_unstaged := cfg
	cfg_unstaged.gdn_staged = false
	rep_unstaged := compute_plan(cfg_unstaged, 96.0, 1792.0)
	assert rep_unstaged.recurrent_gib < rep.recurrent_gib
	assert rep_unstaged.staging_gib < rep.staging_gib

	// kv_resident_tokens caps resident KV pool proportionally
	mut cfg_res := cfg
	cfg_res.kv_resident_tokens = int(rep.total_context_tokens / 2)
	rep_res := compute_plan(cfg_res, 96.0, 1792.0)
	assert math.abs(rep_res.kv_pool_gib - (rep.kv_pool_gib * 0.5)) < 1e-6
}

fn test_validate_plan_fits_and_rejects_oversized() {
	cfg := config.RuntimeConfig{}
	ok_rep := validate_plan(cfg, 256.0, 1792.0) or {
		assert false, 'expected plan to fit on 256 GiB card: ${err}'
		return
	}
	assert ok_rep.fits

	mut failed := false
	_ := validate_plan(cfg, 8.0, 1792.0) or {
		failed = true
		PlanReport{}
	}
	assert failed
}

fn test_compute_plan_hw_fingerprint_and_loop_depth_routing() {
	base_cfg := config.RuntimeConfig{
		max_batch_size: 4
		contexts:       4
		max_seq_len:    65536
		page_size:      256
		kv_codec:       'nvfp4'
		loop_passes:    1
	}
	rep1 := compute_plan(base_cfg, 96.0, 1792.0)
	rep1_bw := compute_plan(base_cfg, 96.0, 1008.0)
	assert rep1.hw_fingerprint.len == 64
	assert rep1_bw.hw_fingerprint.len == 64
	assert rep1.hw_fingerprint != rep1_bw.hw_fingerprint
	assert rep1.recommended_loop_depth == 1

	// Looped-depth model routes pass-1 depth via Pass1DepthRouter in [1..loop_passes].
	mut looped_cfg := base_cfg
	looped_cfg.loop_passes = 4
	rep_spacious := compute_plan(looped_cfg, 256.0, 1792.0)
	assert rep_spacious.recommended_loop_depth >= 1 && rep_spacious.recommended_loop_depth <= 4

	rep_tight := compute_plan(looped_cfg, 48.0, 1792.0)
	assert rep_tight.recommended_loop_depth >= 1 && rep_tight.recommended_loop_depth <= 4
	assert rep_tight.recommended_loop_depth <= rep_spacious.recommended_loop_depth
}
