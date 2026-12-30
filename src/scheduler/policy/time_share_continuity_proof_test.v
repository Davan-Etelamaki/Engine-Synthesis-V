// Scope: Unit proof for time-share scheduling policy credit-banking bounds, Banker KV page growth guard, sm_87 SKU calibration, and order-3 Whittaker-Eilers thermal smoother.
// Targets: new_time_share_policy, record_step, banker_kv_growth_safe, apply_kv_lease_bound, apply_kv_lease_bound_for_slots, read_cgroup_mem_stats, hardware_physics_for_sku, orin_nano_8g_host_ram_bytes, smooth3, whittaker_band3_ldlt_solve, PowerClockGovernor, DispatchGuard.
// Invariants: quiet decode-only steps never bank unbounded negative prefill credit; Banker admission avoids deadlocks (0/2000) while tightening unsafe multi-slot leases; sm_87 matches real 7912505344-byte Orin Nano; smooth3 preserves quadratics, cuts noise variance, and fails closed on invalid inputs/pivots.
module policy

import math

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

fn calc_diff_variance(xs []f64) f64 {
	if xs.len < 2 {
		return 0.0
	}
	mut sum := 0.0
	for i := 1; i < xs.len; i++ {
		d := xs[i] - xs[i - 1]
		sum += d * d
	}
	return sum / f64(xs.len - 1)
}

fn verify_whittaker_residual(y []f64, z []f64, lambda f64) f64 {
	n := y.len
	coeffs := [-1.0, 3.0, -3.0, 1.0]
	mut az := z.clone()
	for r := 0; r <= n - 4; r++ {
		mut d3 := 0.0
		for a := 0; a < 4; a++ {
			d3 += coeffs[a] * z[r + a]
		}
		for a := 0; a < 4; a++ {
			az[r + a] += lambda * coeffs[a] * d3
		}
	}
	mut max_res := 0.0
	for i := 0; i < n; i++ {
		err_i := math.abs(az[i] - y[i])
		if err_i > max_res {
			max_res = err_i
		}
	}
	return max_res
}

fn test_whittaker_smooth3_recovery_guards_and_governor_wiring() {
	// Short lengths (0, 1, 2, 3) return finite clones with zero OOB.
	s0 := smooth3([]f64{}, 10.0)!
	assert s0.len == 0
	for len_k in 1 .. 4 {
		mut short_y := []f64{len: len_k}
		for i in 0 .. len_k {
			short_y[i] = f64(i * 3 + 1)
		}
		got := smooth3(short_y, 25.0)!
		assert got == short_y
	}
	// Exact normal-equation residual check for boundary sizes 4, 5, 6 and interior 16.
	for n in [4, 5, 6, 16] {
		mut yn := []f64{len: n}
		for i in 0 .. n {
			yn[i] = 10.0 + f64(i) * 1.5 + if i % 2 == 0 { 2.0 } else { -2.0 }
		}
		zn := smooth3(yn, 12.0)!
		assert zn.len == n
		assert verify_whittaker_residual(yn, zn, 12.0) < 1e-10
	}
	// lambda == 0 reproduces input bit-exact.
	y_raw := [1.0, 5.0, 2.0, 8.0, 3.0, 9.0]
	assert smooth3(y_raw, 0.0)! == y_raw

	// Order-3 penalty annihilates quadratic polynomials (D_3 y == 0).
	mut quad := []f64{len: 24}
	for i in 0 .. 24 {
		x := f64(i)
		quad[i] = 3.0 - 0.5 * x + 0.1 * x * x
	}
	quad_out := smooth3(quad, 50.0)!
	for i in 0 .. 24 {
		assert math.abs(quad_out[i] - quad[i]) < 1e-9
	}

	// Noisy ramp + step recovery: variance of first differences and MSE vs clean signal drop sharply.
	n_sig := 64
	mut clean := []f64{len: n_sig}
	mut noisy := []f64{len: n_sig}
	for i in 0 .. n_sig {
		base := 40.0 + 0.4 * f64(i) + if i >= 32 { 15.0 } else { 0.0 }
		noise := if i % 2 == 0 { 2.5 } else { -2.5 }
		clean[i] = base
		noisy[i] = base + noise
	}
	sm := smooth3(noisy, 25.0)!
	assert verify_whittaker_residual(noisy, sm, 25.0) < 1e-9
	var_in := calc_diff_variance(noisy)
	var_out := calc_diff_variance(sm)
	assert var_out < 0.08 * var_in, 'expected diff variance reduction: out=${var_out} in=${var_in}'
	mut mse_in := 0.0
	mut mse_out := 0.0
	for i in 0 .. n_sig {
		di := noisy[i] - clean[i]
		do_ := sm[i] - clean[i]
		mse_in += di * di
		mse_out += do_ * do_
	}
	assert mse_out < 0.35 * mse_in, 'expected MSE reduction: out=${mse_out} in=${mse_in}'

	// Fail-closed error paths: negative/NaN/Inf lambda and non-finite samples.
	if _ := smooth3(y_raw, -1.0) {
		assert false, 'negative lambda must fail closed'
	}
	if _ := smooth3(y_raw, math.nan()) {
		assert false, 'NaN lambda must fail closed'
	}
	if _ := smooth3(y_raw, math.inf(1)) {
		assert false, 'Inf lambda must fail closed'
	}
	if _ := smooth3(y_raw, 1e10) {
		assert false, 'ill-conditioned lambda > max_smooth3_lambda (1e10) must fail closed'
	}
	if _ := smooth3(y_raw, 1e15) {
		assert false, 'ill-conditioned lambda > max_smooth3_lambda (1e15) must fail closed'
	}
	if _ := smooth3([1.0, math.nan()], 1.0) {
		assert false, 'NaN input (n=2) must fail closed'
	}
	if _ := smooth3([1.0, 2.0, 3.0, math.inf(-1), 5.0], 1.0) {
		assert false, 'Inf input (n=5) must fail closed'
	}

	// Direct non-positive / singular / mismatched LDL^T pivot guard checks.
	if _ := whittaker_band3_ldlt_solve([1.0, 1.0, 1.0, 1.0], [2.0, 2.0, 2.0, 0.0],
		[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])
	{
		assert false, 'indefinite matrix non-positive pivot must fail closed'
	}
	if _ := whittaker_band3_ldlt_solve([0.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0],
		[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0])
	{
		assert false, 'zero pivot must fail closed'
	}
	if _ := whittaker_band3_ldlt_solve([1.0, 1.0], [0.0], [0.0, 0.0], [0.0, 0.0], [
		1.0,
		1.0,
	]) {
		assert false, 'mismatched band lengths must fail closed'
	}
	if _ := whittaker_band3_ldlt_solve([1.0, math.nan()], [0.0, 0.0], [0.0, 0.0], [
		0.0,
		0.0,
	],
		[1.0, 1.0])
	{
		assert false, 'non-finite band entry must fail closed'
	}

	// Real PowerClockGovernor wiring: elevated trend keeps boost conservative on a single dip,
	// hot smoothed trend keeps power_capped when raw dips below temp_warn_c, non-finite temps
	// (NaN/+Inf/-Inf) clamp immediately, cold->crit/emerg trip immediately, and FIFO eviction
	// drops oldest hot values once > temp_history_cap samples arrive.
	mut gov := new_power_clock_governor()
	for i in 0 .. 8 {
		tmp := f32(74.0) + f32(i) * f32(0.5)
		_ = gov.evaluate(PowerClockTelemetry{
			temp_c:         tmp
			power_w:        250.0
			tdp_w:          450.0
			sm_util_pct:    80.0
			active_decodes: 1
		})
	}
	assert gov.temp_history.len == 8
	assert gov.smoothed_temp_c > 75.0 && gov.smoothed_temp_c < 79.0
	dip := gov.evaluate(PowerClockTelemetry{
		temp_c:         70.0
		power_w:        250.0
		tdp_w:          450.0
		sm_util_pct:    80.0
		active_decodes: 1
	})
	assert dip.state == .nominal && dip.target_sm_mhz == gov.base_sm_mhz

	// Hot trend >= temp_warn_c keeps .power_capped even when raw sample dips slightly below warn.
	mut hot_gov := new_power_clock_governor()
	for _ in 0 .. 8 {
		_ = hot_gov.evaluate(PowerClockTelemetry{
			temp_c:         81.0
			power_w:        250.0
			tdp_w:          450.0
			sm_util_pct:    80.0
			active_decodes: 1
		})
	}
	hot_dip := hot_gov.evaluate(PowerClockTelemetry{
		temp_c:         77.0
		power_w:        250.0
		tdp_w:          450.0
		sm_util_pct:    80.0
		active_decodes: 1
	})
	assert hot_gov.smoothed_temp_c >= hot_gov.temp_warn_c
	assert hot_dip.state == .power_capped

	// Non-finite readings (NaN, +Inf, -Inf) fail closed to emergency_clamp without polluting history.
	prev_hist_len := gov.temp_history.len
	for bad_temp in [f32(math.nan()), f32(math.inf(1)), f32(math.inf(-1))] {
		trip := gov.evaluate(PowerClockTelemetry{
			temp_c:         bad_temp
			power_w:        200.0
			tdp_w:          450.0
			sm_util_pct:    50.0
			active_decodes: 1
		})
		assert trip.state == .emergency_clamp
		assert gov.temp_history.len == prev_hist_len
	}

	// Externally poisoned NaN inside temp_history is sanitized cleanly on next evaluate.
	gov.temp_history << math.nan()
	_ = gov.evaluate(PowerClockTelemetry{
		temp_c:         60.0
		power_w:        200.0
		tdp_w:          450.0
		sm_util_pct:    50.0
		active_decodes: 1
	})
	for hv in gov.temp_history {
		assert is_finite_f64(hv)
	}

	// FIFO eviction: after 40 samples at 60.0, all retained entries are 60.0 and smoothed converges.
	for _ in 0 .. 40 {
		_ = gov.evaluate(PowerClockTelemetry{
			temp_c:         60.0
			power_w:        200.0
			tdp_w:          450.0
			sm_util_pct:    50.0
			active_decodes: 1
		})
	}
	assert gov.temp_history.len == temp_history_cap
	for hv in gov.temp_history {
		assert math.abs(hv - 60.0) < 1e-6
	}
	assert math.abs(f64(gov.smoothed_temp_c) - 60.0) < 1e-4

	// Immediate raw critical and emergency trips bypass cold history.
	crit_trip := gov.evaluate(PowerClockTelemetry{
		temp_c:         gov.temp_crit_c
		power_w:        200.0
		tdp_w:          450.0
		sm_util_pct:    80.0
		active_decodes: 1
	})
	assert crit_trip.state == .thermal_back_off
	emerg_trip := gov.evaluate(PowerClockTelemetry{
		temp_c:         gov.temp_emerg_c
		power_w:        200.0
		tdp_w:          450.0
		sm_util_pct:    80.0
		active_decodes: 1
	})
	assert emerg_trip.state == .emergency_clamp
}

fn test_dispatch_guard_beancounters_barrier_limit_and_poll_reserve() {
	mut g := new_dispatch_guard(.ada_sm89)
	assert g.limit_vram_mib == 768
	assert g.barrier_vram_mib == 1280
	assert g.poll_reserve_mib == 256

	// Above barrier (1536 MiB): normal request allowed; poll sees barrier at 1280+256=1536.
	v_ok := g.check_dispatch(16, 1536, 512)
	assert v_ok.allowed && v_ok.reason == 'ok'
	v_poll_ok := g.check_dispatch_with_mode(16, 1536, 512, false, true)
	assert v_poll_ok.allowed && v_poll_ok.reason == 'ok'
	v_poll_shed := g.check_dispatch_with_mode(16, 1535, 512, false, true)
	assert !v_poll_shed.allowed && v_poll_shed.reason == 'vram_barrier_shed'
	assert g.barrier_sheds == 1

	// Between hard limit (768) and soft barrier (1280): normal sheds, critical proceeds.
	v_shed := g.check_dispatch(16, 1000, 512)
	assert !v_shed.allowed && v_shed.reason == 'vram_barrier_shed'
	assert g.barrier_sheds == 2
	v_crit := g.check_dispatch_with_mode(16, 1000, 512, true, false)
	assert v_crit.allowed && v_crit.reason == 'barrier_critical_ok'
	v_crit_clamp := g.check_dispatch_with_mode(999, 1000, 512, true, false)
	assert v_crit_clamp.allowed && v_crit_clamp.reason == 'barrier_critical_clamped'
	assert v_crit_clamp.clamped_rows == g.max_batch_rows

	// Literal DispatchGuard{ min_free_vram_mib: 512 } must honor 512 without silent barrier shift.
	mut g_lit := DispatchGuard{
		min_free_vram_mib: 512
	}
	assert g_lit.limit_vram_mib == 0 && g_lit.barrier_vram_mib == 0
	assert g_lit.check_dispatch(16, 512, 512).allowed
	v_lit_blk := g_lit.check_dispatch(16, 511, 512)
	assert !v_lit_blk.allowed && v_lit_blk.reason == 'vram_below_floor'

	// Poll reserve lifts hard floor from 768 -> 1024 for readiness probes.
	v_poll_hard := g.check_dispatch_with_mode(16, 1000, 512, true, true)
	assert !v_poll_hard.allowed && v_poll_hard.reason == 'vram_below_floor'
	assert g.blocks_total == 1

	// Below hard limit (700 < 768): even critical dispatch is blocked.
	v_hard := g.check_dispatch_with_mode(16, 700, 512, true, false)
	assert !v_hard.allowed && v_hard.reason == 'vram_below_floor'
	assert g.blocks_total == 2

	// Overflow-safe huge poll_reserve_mib saturates to u64 max instead of wrapping.
	g.poll_reserve_mib = u64(0xffffffffffffffff)
	v_ovf := g.check_dispatch_with_mode(16, 8192, 512, true, true)
	assert !v_ovf.allowed && v_ovf.reason == 'vram_below_floor'
	assert g.blocks_total == 3
}
