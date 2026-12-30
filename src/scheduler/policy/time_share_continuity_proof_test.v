// Scope: Unit proof for time-share scheduling policy credit-banking bounds, Banker KV page growth guard, and sm_87 SKU calibration.
// Targets: new_time_share_policy, record_step, banker_kv_growth_safe, apply_kv_lease_bound, apply_kv_lease_bound_for_slots, read_cgroup_mem_stats, hardware_physics_for_sku, orin_nano_8g_host_ram_bytes.
// Invariants: quiet decode-only steps never bank unbounded negative prefill credit; Banker admission avoids deadlocks (0/2000) while tightening unsafe multi-slot leases; sm_87 matches real 7912505344-byte Orin Nano.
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

fn test_sm87_jetson_orin_nano_calibration() {
	nano := hardware_physics_for_sku('orin_nano_super_8g')
	nano_alias := hardware_physics_for_sku('sm_87_nano')
	assert nano.vram_per_gpu_mb == u64(7546)
	assert nano_alias.vram_per_gpu_mb == u64(7546)
	assert nano.hbm_bw_gbps == 98.11
	assert nano.pcie_bw_gbps == 98.11
	assert nano.power_mode_watts == 25.0
	// Cross-check against real Jetson /health host_ram_total_bytes = 7912505344 (~7.37 GiB).
	derived_mib := (orin_nano_8g_host_ram_bytes + u64(524288)) / u64(1_048_576)
	assert derived_mib == nano.vram_per_gpu_mb
	agx := hardware_physics_for_sku('agx_orin_64g')
	assert agx.power_mode_watts == 60.0
}

fn test_banker_kv_growth_safe_fail_closed_and_lease_bound() {
	// Fail-closed malformed/boundary inputs.
	assert !banker_kv_growth_safe([]int{}, []int{}, 10, 0, 1)
	assert !banker_kv_growth_safe([1, 2], [4], 10, 0, 1)
	assert !banker_kv_growth_safe([1, 2], [4, 5], 10, -1, 1)
	assert !banker_kv_growth_safe([1, 2], [4, 5], 10, 2, 1)
	assert !banker_kv_growth_safe([1, 2], [4, 5], -1, 0, 1)
	assert !banker_kv_growth_safe([1, 2], [4, 5], 10, 0, -1)
	assert !banker_kv_growth_safe([1, 2], [4, 5], 2, 0, 3)
	assert !banker_kv_growth_safe([-1, 2], [4, 5], 10, 0, 1)
	assert !banker_kv_growth_safe([5, 2], [4, 5], 10, 0, 1)
	// Overflow-checked alloc + grant.
	assert !banker_kv_growth_safe([banker_max_i32 - 1], [banker_max_i32], 10, 0, 2)
	// Grant exceeding slot max_need.
	assert !banker_kv_growth_safe([2, 2], [4, 4], 10, 0, 3)

	// Safe vs unsafe grant on classic 3-slot Banker example (total=10, avail=3).
	assert banker_kv_growth_safe([2, 3, 2], [5, 4, 6], 3, 1, 1) // slot 1 finishes -> work=6 -> all finish
	assert !banker_kv_growth_safe([2, 3, 2], [6, 7, 6], 3, 0, 2) // post: avail=1, needs=[2,4,4] -> deadlock!
	assert banker_kv_growth_safe([2, 3, 2], [6, 7, 6], 3, 0, 0) == false

	// Heap path (> 64 slots) preserves safety semantics.
	big_n := banker_inline_slot_cap + 8
	big_allocs := []int{len: big_n, init: 1}
	big_max := []int{len: big_n, init: 3}
	assert banker_kv_growth_safe(big_allocs, big_max, 2, 0, 1)
	assert !banker_kv_growth_safe(big_allocs, big_max, 1, 0, 1)

	// Production callers apply_kv_lease_bound and apply_kv_lease_bound_for_slots:
	// preserve existing fair-share/reserve contracts & prove real Banker tightening.
	assert apply_kv_lease_bound(100, 20, 100, 0, 10) == 70
	assert apply_kv_lease_bound(100, 20, 100, 3, 10) == 18
	assert apply_kv_lease_bound(10, 95, 100, 1, 10) == 0
	assert apply_kv_lease_bound(10, 0, banker_max_i32, 0, 0) == 10
	// Two active jobs (alloc=4, max_need=15 => need=11 each), free=12, reserve=0:
	// fair-share ceiling is ceil(12/3)=4, which leaves avail=8 < 11 (DEADLOCK!).
	// apply_kv_lease_bound_for_slots tightens grant from 4 down to 1 (avail=11).
	assert apply_kv_lease_bound(15, 8, 20, 2, 0) == 4
	assert apply_kv_lease_bound_for_slots(15, 15, [4, 4], [15, 15], 12, 0) == 1
	// Already-deadlocked active state returns 0 fail-closed.
	assert apply_kv_lease_bound_for_slots(4, 4, [4, 4], [15, 15], 10, 0) == 0
	// Safe multi-slot state returns full fair-share grant.
	assert apply_kv_lease_bound_for_slots(10, 10, [2, 2], [6, 6], 12, 0) == 4
}

struct KvSimRng {
mut:
	state u64
}

fn (mut r KvSimRng) next_u64() u64 {
	mut x := r.state
	x ^= x << 13
	x ^= x >> 7
	x ^= x << 17
	r.state = x
	return x
}

fn (mut r KvSimRng) next_range(lo int, hi int) int {
	span := u64(hi - lo + 1)
	return lo + int(r.next_u64() % span)
}

fn run_kv_schedule_sim(seed u64, use_banker bool) bool {
	mut rng := KvSimRng{
		state: seed
	}
	slots := rng.next_range(3, 6)
	total_pages := rng.next_range(12, 24)
	mut allocs := []int{len: slots, init: 0}
	mut max_needs := []int{len: slots, init: 0}
	mut done := []bool{len: slots, init: false}
	for i := 0; i < slots; i++ {
		// Individual max need fits inside pool; combined sum intentionally exceeds pool
		// so naive greedy grants can deadlock while Banker admission guarantees completion.
		max_needs[i] = rng.next_range(total_pages / 2, total_pages - 1)
	}
	mut avail := total_pages
	mut done_cnt := 0
	mut deferred_streak := 0
	max_steps := slots * total_pages * 4
	for step := 0; step < max_steps && done_cnt < slots; step++ {
		idx := rng.next_range(0, slots - 1)
		if done[idx] {
			continue
		}
		rem := max_needs[idx] - allocs[idx]
		if rem <= 0 {
			avail += allocs[idx]
			allocs[idx] = 0
			done[idx] = true
			done_cnt++
			deferred_streak = 0
			continue
		}
		// Ensure progress if Banker deferred repeatedly by checking if any active slot can safely grow.
		mut target_idx := idx
		mut grant := rng.next_range(1, rem)
		if grant > avail {
			grant = avail
		}
		if use_banker && deferred_streak >= slots {
			mut picked := false
			for j := 0; j < slots; j++ {
				if done[j] {
					continue
				}
				rem_j := max_needs[j] - allocs[j]
				if rem_j <= avail && banker_kv_growth_safe(allocs, max_needs, avail, j, rem_j) {
					target_idx = j
					grant = rem_j
					picked = true
					break
				}
			}
			if !picked {
				for j := 0; j < slots; j++ {
					if !done[j] && avail >= 1
						&& banker_kv_growth_safe(allocs, max_needs, avail, j, 1) {
						target_idx = j
						grant = 1
						picked = true
						break
					}
				}
			}
			if !picked {
				return true // deadlocked (must never happen under Banker!)
			}
		} else if grant <= 0 {
			deferred_streak++
			continue
		}
		allow := if use_banker {
			banker_kv_growth_safe(allocs, max_needs, avail, target_idx, grant)
		} else {
			grant <= avail
		}
		if allow {
			allocs[target_idx] += grant
			avail -= grant
			deferred_streak = 0
			if allocs[target_idx] == max_needs[target_idx] {
				avail += allocs[target_idx]
				allocs[target_idx] = 0
				done[target_idx] = true
				done_cnt++
			}
		} else {
			deferred_streak++
		}
		// Detect true deadlock under greedy: no remaining slot can finish with avail.
		if !use_banker && avail == 0 {
			mut any_finished := false
			for j := 0; j < slots; j++ {
				if !done[j] && allocs[j] == max_needs[j] {
					any_finished = true
					break
				}
			}
			if !any_finished {
				return true
			}
		}
	}
	return done_cnt != slots
}

fn test_banker_2000_concurrent_kv_growth_schedules_zero_deadlocks() {
	mut banker_deadlocks := 0
	mut greedy_deadlocks := 0
	for s := 0; s < 2000; s++ {
		seed := u64(0x9e3779b97f4a7c15) ^ u64(s + 1) * u64(0xbf58476d1ce4e5b9)
		if run_kv_schedule_sim(seed, true) {
			banker_deadlocks++
		}
		if run_kv_schedule_sim(seed, false) {
			greedy_deadlocks++
		}
	}
	assert banker_deadlocks == 0, 'Banker-guarded admission deadlocked ${banker_deadlocks}/2000 schedules'
	assert greedy_deadlocks > 0, 'expected greedy baseline to deadlock on contending schedules'
}
