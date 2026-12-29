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
