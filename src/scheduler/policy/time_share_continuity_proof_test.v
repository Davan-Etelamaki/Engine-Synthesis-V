// Scope: Unit proof for time-share scheduling policy credit-banking bounds.
// Targets: new_time_share_policy, record_step.
// Invariants: quiet decode-only steps never bank unbounded negative prefill credit.
module policy

fn test_time_share_no_negative_credit_banking_after_quiet_decode() {
	mut ts := new_time_share_policy()
	// 100 quiet decode-only steps (15ms each) must not bank -200ms of prefill credit.
	for _ in 0 .. 100 {
		ts.record_step(0, 15_000_000)
	}
	assert ts.decode_debt_ns == -20_000_000

	// A 10K-token ingest chunk (60ms prefill) adds 60ms * 0.70 = +42ms debt,
	// pushing decode_debt_ns to +22ms so prefill yields immediately after 1 chunk.
	ts.record_step(60_000_000, 0)
	assert ts.decode_debt_ns == 22_000_000
	assert ts.should_yield_prefill(1) == true
	assert ts.yield_count == 1
	_ = read_cgroup_mem_stats()
}

fn test_cgroup_mem_stats_utilization_uses_min_nonzero_high_and_max() {
	// MemoryHigh (8 GiB) tighter than MemoryMax (16 GiB): 7.6 GiB / 8 GiB = 0.95 >= 0.92 pause.
	cg_hi := CgroupMemStats{
		current_bytes: u64(7600) * 1024 * 1024
		high_bytes:    u64(8000) * 1024 * 1024
		max_bytes:     u64(16000) * 1024 * 1024
		valid:         true
	}
	ratio_hi := cg_hi.utilization_ratio()
	assert ratio_hi > 0.94 && ratio_hi < 0.96
	mut pacer := OomdPacer{}
	psi := PsiMemoryStats{}
	verdict := pacer.evaluate(&psi, cg_hi, 0.0)
	assert verdict.pause_admissions

	// Only max_bytes set (high_bytes == 0): uses max_bytes.
	cg_max := CgroupMemStats{
		current_bytes: u64(4000) * 1024 * 1024
		high_bytes:    0
		max_bytes:     u64(16000) * 1024 * 1024
		valid:         true
	}
	ratio_max := cg_max.utilization_ratio()
	assert ratio_max > 0.24 && ratio_max < 0.26

	// MemoryMax tighter than MemoryHigh: uses max_bytes.
	cg_tight_max := CgroupMemStats{
		current_bytes: u64(5000) * 1024 * 1024
		high_bytes:    u64(16000) * 1024 * 1024
		max_bytes:     u64(10000) * 1024 * 1024
		valid:         true
	}
	ratio_tm := cg_tight_max.utilization_ratio()
	assert ratio_tm > 0.49 && ratio_tm < 0.51

	// Winning parent level (cur=12G, level_high=0, level_max=16G) yields 0.75 (not 12/10 = 1.20).
	cg_level := CgroupMemStats{
		current_bytes: u64(12) * 1024 * 1024 * 1024
		high_bytes:    0
		max_bytes:     u64(16) * 1024 * 1024 * 1024
		valid:         true
	}
	ratio_level := cg_level.utilization_ratio()
	assert ratio_level > 0.74 && ratio_level < 0.76
}
