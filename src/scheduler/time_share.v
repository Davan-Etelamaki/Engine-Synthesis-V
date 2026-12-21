module scheduler

// Time-share decode-debt scheduler, layer-major prefill window yielding
// (WINDOW_CAP), and short-prompt prefill schedule interval coalescing.

pub struct TimeSharePolicy {
pub mut:
	decode_share                    f64 = 0.70
	decode_debt_ns                  i64
	max_debt_ns                     i64 = 200_000_000
	holds_chain                     bool
	preemption_debt                 i64
	window_cap                      int = 1024
	prefill_schedule_interval_steps int
	short_prompt_threshold          int = 256
	coalesce_wait_steps             int
	yield_count                     u64
	coalesce_flushes                u64
	enabled                         bool = true
}

pub fn new_time_share_policy() TimeSharePolicy {
	return TimeSharePolicy{}
}

fn clamp_decode_share(v f64) f64 {
	if v < 0.10 {
		return 0.10
	}
	if v > 0.95 {
		return 0.95
	}
	return v
}

// record_step updates decode_debt_ns from observed GPU prefill and decode
// step durations. Positive debt means prefill exceeded its time share and
// owes GPU time back to decode.
pub fn (mut p TimeSharePolicy) record_step(prefill_ns i64, decode_ns i64) {
	if !p.enabled {
		return
	}
	pf := if prefill_ns > 0 { prefill_ns } else { i64(0) }
	dc := if decode_ns > 0 { decode_ns } else { i64(0) }
	share := clamp_decode_share(p.decode_share)
	// Expected balance: decode gets `share`, prefill gets `1 - share`.
	// Net debt delta = pf * share - dc * (1 - share).
	delta := i64(f64(pf) * share - f64(dc) * (1.0 - share))
	p.decode_debt_ns += delta
	cap := if p.max_debt_ns > 0 { p.max_debt_ns } else { i64(200_000_000) }
	if p.decode_debt_ns > cap {
		p.decode_debt_ns = cap
	}
	neg_floor := if cap < i64(20_000_000) { -cap } else { i64(-20_000_000) }
	if p.decode_debt_ns < neg_floor {
		p.decode_debt_ns = neg_floor
	}
	if pf > 0 && dc == 0 && p.holds_chain {
		p.preemption_debt += pf
		if p.preemption_debt > cap {
			p.preemption_debt = cap
		}
	} else if dc > 0 && p.preemption_debt > 0 {
		p.preemption_debt -= dc
		if p.preemption_debt < 0 {
			p.preemption_debt = 0
		}
	}
}

// should_yield_prefill returns true when active decodes exist, prefill does not
// hold an uninterruptible chain lock, and accumulated decode/preemption debt is positive.
pub fn (mut p TimeSharePolicy) should_yield_prefill(active_decodes int) bool {
	if !p.enabled || active_decodes <= 0 || p.holds_chain {
		return false
	}
	if p.decode_debt_ns > 0 || p.preemption_debt > 0 {
		p.yield_count++
		return true
	}
	return false
}

// apply_window_cap enforces the layer-major prefill WINDOW_CAP when decode
// lanes are concurrently active.
pub fn (p &TimeSharePolicy) apply_window_cap(requested_chunk int, active_decodes int) int {
	if requested_chunk <= 0 {
		return 0
	}
	if !p.enabled || active_decodes <= 0 || p.window_cap <= 0 {
		return requested_chunk
	}
	return if requested_chunk > p.window_cap { p.window_cap } else { requested_chunk }
}

// should_coalesce_short_prefill implements --prefill-schedule-interval
// coalescing for short prompts when decodes are active. Returns true to defer
// launch until the interval elapses or a non-short prompt arrives.
pub fn (mut p TimeSharePolicy) should_coalesce_short_prefill(pending_short_count int, max_prompt_len int, active_decodes int) bool {
	if !p.enabled || p.prefill_schedule_interval_steps <= 0 {
		p.coalesce_wait_steps = 0
		return false
	}
	if pending_short_count <= 0 || active_decodes <= 0 {
		p.coalesce_wait_steps = 0
		return false
	}
	thresh := if p.short_prompt_threshold > 0 { p.short_prompt_threshold } else { 256 }
	if max_prompt_len > thresh {
		// Long prompt present: flush immediately without delaying.
		p.coalesce_wait_steps = 0
		p.coalesce_flushes++
		return false
	}
	p.coalesce_wait_steps++
	if p.coalesce_wait_steps < p.prefill_schedule_interval_steps {
		return true
	}
	p.coalesce_wait_steps = 0
	p.coalesce_flushes++
	return false
}
