module policy

pub struct RequestBudgetInput {
pub:
	prompt_tokens          int
	cached_prefix_tokens   int
	max_tokens             int    // 0 = omitted; covers max_tokens / max_completion_tokens / max_output_tokens
	min_tokens             int
	n                      int    = 1
	best_of                int    = 1
	enable_thinking        bool   = true
	thinking_budget_tokens int
	reasoning_effort       string // '', 'none', 'off', 'low', 'medium', 'high', 'xhigh', 'auto'
	is_decision_only       bool   // System One choice/score/noul -> 1-token decision, 0 draft slack
	is_extraction          bool   // System One clairic fields extraction
	extraction_fields      int
	draft_tokens           int
	page_size              int    = 256
	model_max_seq_len      int    = 393216
}

pub struct RequestContextBudget {
pub:
	effective_max_output int
	max_context_tokens   int
	new_kv_tokens        int
	reserved_pages       int
	branch_factor        int
	exceeds_model_limit  bool
}

pub fn compute_request_context_budget(inp RequestBudgetInput) RequestContextBudget {
	ps := if inp.page_size > 0 { inp.page_size } else { 256 }
	limit := if inp.model_max_seq_len > 0 { inp.model_max_seq_len } else { 393216 }
	pt := if inp.prompt_tokens > 0 { inp.prompt_tokens } else { 0 }

	mut branch := 1
	if inp.n > branch {
		branch = inp.n
	}
	if inp.best_of > branch {
		branch = inp.best_of
	}

	if pt >= limit {
		return RequestContextBudget{
			effective_max_output: 0
			max_context_tokens:   limit
			new_kv_tokens:        0
			reserved_pages:       (pt + ps - 1) / ps
			branch_factor:        branch
			exceeds_model_limit:  true
		}
	}

	remaining := limit - pt
	mut eff_out := 0
	eff_key := inp.reasoning_effort.trim_space().to_lower()
	if inp.is_decision_only {
		eff_out = 1
	} else if inp.max_tokens > 0 {
		eff_out = inp.max_tokens
		if inp.min_tokens > eff_out {
			eff_out = inp.min_tokens
		}
	} else if inp.is_extraction {
		mut ext := inp.extraction_fields * 64 + 128
		if ext < 128 {
			ext = 128
		}
		if ext > 4096 {
			ext = 4096
		}
		eff_out = ext
	} else if eff_key == 'none' || eff_key == 'off' || eff_key == 'disabled' {
		eff_out = 2048
	} else if inp.thinking_budget_tokens > 0 {
		eff_out = inp.thinking_budget_tokens + 1024
	} else {
		eff_out = match eff_key {
			'minimal' { 512 }
			'low' { 1024 }
			'medium', 'med' { 4096 }
			'high' { 8192 }
			'xhigh', 'max', 'maximum' { 32768 }
			'auto', 'adaptive' { 4096 }
			else { if !inp.enable_thinking { 2048 } else { 4096 } }
		}
	}

	if eff_out > remaining {
		eff_out = remaining
	}
	if eff_out < 1 {
		eff_out = 1
	}

	draft_slack := if inp.is_decision_only || eff_out <= 1 {
		0
	} else if inp.draft_tokens > 0 {
		if inp.draft_tokens < eff_out { inp.draft_tokens } else { eff_out }
	} else {
		0
	}

	mut cached := inp.cached_prefix_tokens
	if cached < 0 {
		cached = 0
	}
	if cached > pt {
		cached = pt
	}
	new_prompt := pt - cached
	new_kv := new_prompt + branch * (eff_out + draft_slack)
	slack_page := if inp.is_decision_only || eff_out <= 1 { 0 } else { 1 }
	pages := if new_kv <= 0 { 1 } else { (new_kv + ps - 1) / ps + slack_page }

	mut max_ctx := pt + eff_out
	if max_ctx > limit {
		max_ctx = limit
	}

	return RequestContextBudget{
		effective_max_output: eff_out
		max_context_tokens:   max_ctx
		new_kv_tokens:        new_kv
		reserved_pages:       pages
		branch_factor:        branch
		exceeds_model_limit:  false
	}
}

// ---------------------------------------------------------------------------
// D8-05: Dynamic prefill chunk sizing (pf_auto), tight adaptive-ceiling KV
// lease bound (apply_kv_lease_bound), boot-time hybrid seat-budget estimator,
// and per-GPU-class DispatchGuard.
// ---------------------------------------------------------------------------

// pf_auto dynamically scales prefill chunk size from prompt length, active
// decode pressure, and free KV pages, clamped to [min_chunk, max_chunk] and
// page-aligned when >= page_size.
pub fn pf_auto(prompt_len int, active_decodes int, free_kv_pages int, page_size int, min_chunk int, max_chunk int) int {
	ps := if page_size > 0 { page_size } else { 256 }
	lo := if min_chunk > 0 { min_chunk } else { 64 }
	hi := if max_chunk >= lo { max_chunk } else { lo }
	pl := if prompt_len > 0 { prompt_len } else { lo }

	mut target := hi
	if pl < target {
		target = pl
	}
	// Under concurrent decode pressure, scale chunk down inversely with decode count
	// so ITL remains smooth while still amortizing prefill matmuls.
	if active_decodes > 0 {
		div := active_decodes + 1
		scaled := hi / div
		if scaled < target {
			target = scaled
		}
	}
	// Bound by half of currently free KV token capacity to leave headroom for decodes.
	if free_kv_pages > 0 {
		free_tok_cap := (free_kv_pages * ps) / 2
		if free_tok_cap > 0 && free_tok_cap < target {
			target = free_tok_cap
		}
	}
	if target < lo {
		target = lo
	}
	if target > hi {
		target = hi
	}
	if target >= ps {
		aligned := (target / ps) * ps
		if aligned >= lo {
			target = aligned
		}
	}
	return target
}

// apply_kv_lease_bound computes a tight adaptive-ceiling KV page lease for a
// new or growing request. Prevents any single request from monopolizing the
// pool when concurrent jobs are active while preserving safety_reserve_pages.
pub fn apply_kv_lease_bound(requested_pages int, active_pages int, total_pool_pages int, active_jobs int, safety_reserve_pages int) int {
	if total_pool_pages <= 0 || requested_pages <= 0 {
		return 0
	}
	reserve := if safety_reserve_pages > 0 { safety_reserve_pages } else { 0 }
	used := if active_pages > 0 { active_pages } else { 0 }
	avail := total_pool_pages - used - reserve
	if avail <= 0 {
		return 0
	}
	// Fair-share ceiling when concurrent jobs exist: cap a single lease to
	// max(1, ceil(avail / (active_jobs + 1))) when active_jobs > 0, or full avail
	// when idle.
	mut ceiling := avail
	if active_jobs > 0 {
		slots := active_jobs + 1
		fair := (avail + slots - 1) / slots
		if fair < ceiling {
			ceiling = fair
		}
	}
	if ceiling < 1 {
		ceiling = 1
	}
	return if requested_pages < ceiling { requested_pages } else { ceiling }
}

pub struct SeatBudgetInput {
pub:
	free_vram_bytes           u64
	kv_bytes_per_token        u64
	gdn_state_bytes_per_seat  u64
	activation_overhead_bytes u64
	avg_context_tokens        int = 4096
	safety_fraction           f64 = 0.90
	hard_max_seats            int = 64
}

pub struct SeatBudgetEstimate {
pub:
	max_seats          int
	usable_vram_bytes  u64
	bytes_per_seat     u64
	kv_bytes_per_seat  u64
	gdn_bytes_per_seat u64
}

// estimate_hybrid_seat_budget computes the boot-time safe concurrent seat cap
// for hybrid Attention + GDN/SSM models from free VRAM, KV cost per token, and
// recurrent GDN slot state footprint.
pub fn estimate_hybrid_seat_budget(inp SeatBudgetInput) SeatBudgetEstimate {
	frac := if inp.safety_fraction > 0.1 && inp.safety_fraction <= 1.0 {
		inp.safety_fraction
	} else {
		0.90
	}
	usable_raw := u64(f64(inp.free_vram_bytes) * frac)
	usable := if usable_raw > inp.activation_overhead_bytes {
		usable_raw - inp.activation_overhead_bytes
	} else {
		u64(0)
	}
	ctx := if inp.avg_context_tokens > 0 { u64(inp.avg_context_tokens) } else { u64(4096) }
	kv_seat := inp.kv_bytes_per_token * ctx
	gdn_seat := inp.gdn_state_bytes_per_seat
	per_seat := kv_seat + gdn_seat
	if usable == 0 || per_seat == 0 {
		return SeatBudgetEstimate{
			max_seats:          0
			usable_vram_bytes:  usable
			bytes_per_seat:     per_seat
			kv_bytes_per_seat:  kv_seat
			gdn_bytes_per_seat: gdn_seat
		}
	}
	mut seats := int(usable / per_seat)
	cap := if inp.hard_max_seats > 0 { inp.hard_max_seats } else { 64 }
	if seats > cap {
		seats = cap
	}
	if seats < 0 {
		seats = 0
	}
	return SeatBudgetEstimate{
		max_seats:          seats
		usable_vram_bytes:  usable
		bytes_per_seat:     per_seat
		kv_bytes_per_seat:  kv_seat
		gdn_bytes_per_seat: gdn_seat
	}
}

pub enum GpuClass {
	blackwell_sm120
	hopper_sm90
	ada_sm89
	ampere_sm86
	uma_shared
}

pub struct DispatchGuard {
pub mut:
	gpu_class          GpuClass = .blackwell_sm120
	max_batch_rows     int      = 256
	max_prefill_tokens int      = 4096
	min_free_vram_mib  u64      = 1024
	blocks_total       u64
}

pub struct DispatchVerdict {
pub:
	allowed          bool
	clamped_rows     int
	clamped_prefill  int
	reason           string
}

pub fn classify_gpu_class(compute_cap string, vram_gib f64, is_uma bool) GpuClass {
	if is_uma {
		return .uma_shared
	}
	cc := compute_cap.trim_space()
	if cc.starts_with('12.') || cc.starts_with('10.') {
		return .blackwell_sm120
	}
	if cc.starts_with('9.') {
		return .hopper_sm90
	}
	if cc.starts_with('8.9') {
		return .ada_sm89
	}
	if vram_gib <= 16.0 {
		return .ampere_sm86
	}
	return .ampere_sm86
}

pub fn new_dispatch_guard(gpu_class GpuClass) DispatchGuard {
	return match gpu_class {
		.blackwell_sm120 {
			DispatchGuard{
				gpu_class:          .blackwell_sm120
				max_batch_rows:     512
				max_prefill_tokens: 8192
				min_free_vram_mib:  1024
			}
		}
		.hopper_sm90 {
			DispatchGuard{
				gpu_class:          .hopper_sm90
				max_batch_rows:     512
				max_prefill_tokens: 8192
				min_free_vram_mib:  1024
			}
		}
		.ada_sm89 {
			DispatchGuard{
				gpu_class:          .ada_sm89
				max_batch_rows:     192
				max_prefill_tokens: 4096
				min_free_vram_mib:  768
			}
		}
		.ampere_sm86 {
			DispatchGuard{
				gpu_class:          .ampere_sm86
				max_batch_rows:     128
				max_prefill_tokens: 2048
				min_free_vram_mib:  768
			}
		}
		.uma_shared {
			DispatchGuard{
				gpu_class:          .uma_shared
				max_batch_rows:     64
				max_prefill_tokens: 1024
				min_free_vram_mib:  2048
			}
		}
	}
}

pub fn (mut g DispatchGuard) check_dispatch(batch_rows int, free_vram_mib u64, pending_prefill_toks int) DispatchVerdict {
	if free_vram_mib > 0 && free_vram_mib < g.min_free_vram_mib {
		g.blocks_total++
		return DispatchVerdict{
			allowed:         false
			clamped_rows:    0
			clamped_prefill: 0
			reason:          'vram_below_floor'
		}
	}
	rows := if batch_rows > g.max_batch_rows { g.max_batch_rows } else { batch_rows }
	pf := if pending_prefill_toks > g.max_prefill_tokens {
		g.max_prefill_tokens
	} else {
		pending_prefill_toks
	}
	reason := if rows < batch_rows || pf < pending_prefill_toks { 'clamped' } else { 'ok' }
	return DispatchVerdict{
		allowed:         true
		clamped_rows:    rows
		clamped_prefill: pf
		reason:          reason
	}
}
