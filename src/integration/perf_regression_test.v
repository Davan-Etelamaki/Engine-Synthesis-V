// Scope: Regression guards for drafting coordination, KV prefix consistency, telemetry, and statistical gates.
// Targets: EV/adapt-K, replay bandit ramp, 393k-vs-10k context sizing, SealKV skip, NVTX profiler, and oracles.
// Invariants: non-collapsing draft width, atomic radix eviction, and non-blocking owner-loop cancellation.
module integration

import config
import draft.replay
import draft.store
import kv.core as kv_core
import math
import os
import scheduler.core as sched_core
import scheduler.policy
import sync.stdatomic
import sys
import sys.telemetry
import es_cli

fn helper_sched_default_forward(inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
	if inp.is_prefill {
		return sched_core.ForwardVerifyOutput{}
	}
	return sched_core.ForwardVerifyOutput{
		accepted_count: 0
		next_token:     u32(7)
		finished:       false
	}
}


// ---------------------------------------------------------------------------
// 1. ev_draft + spec_adapt_k coordination non-collapse
// ---------------------------------------------------------------------------

fn test_ev_draft_and_spec_adapt_k_coordination_non_collapse() {
	// End-to-end Scheduler path with both ev_draft_enabled=true and spec_adapt_k=true.
	mut cs := config.new_config_store(config.RuntimeConfig{
		ev_draft_enabled: true
		spec_adapt_k:     true
		draft_tokens:     6
		mtp_draft_tokens: 6
		hybrid_tokens:    8
		gs_mmap_enabled:  false
		gs_mtp_ride:      false
		gs_union:         false
		spec_tree_enabled: false
	})
	mut pt := kv_core.new_page_table(64, 256, true, false)
	mut st := store.new_mmap_store('', 1024)
	mut sched := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sched.set_forward_fn(helper_sched_default_forward)
	sched.set_ev_draft_enabled(true)
	sched.set_adapt_k_enabled(true)
	sched.set_forward_fn(fn (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		if inp.is_prefill {
			return sched_core.ForwardVerifyOutput{
				next_token: u32(500)
				mtp_tokens: [u32(501), 502, 503, 504, 505, 506]
			}
		}
		acc := inp.draft_tokens.len
		base := u32(600 + inp.prefix.len)
		return sched_core.ForwardVerifyOutput{
			accepted_count: acc
			next_token:     base
			mtp_tokens:     [base + 1, base + 2, base + 3, base + 4, base + 5, base + 6]
		}
	})

	jid := sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(10), 11, 12, 13, 14, 15]
		max_new_tokens: 160
	}) or { panic('submit failed: ${err}') }

	mut decode_steps := 0
	mut max_proposed := 0
	mut tail_proposed := []int{}
	for step := 0; step < 80; step++ {
		outs := sched.step_batch() or { panic('step_batch failed: ${err}') }
		mut finished := false
		for o in outs {
			if o.job_id == jid {
				if o.proposed_drafts > 0 {
					decode_steps++
					if o.proposed_drafts > max_proposed {
						max_proposed = o.proposed_drafts
					}
					if decode_steps >= 10 {
						tail_proposed << o.proposed_drafts
					}
				}
				if o.finished {
					finished = true
				}
			}
		}
		if finished {
			break
		}
	}
	assert decode_steps >= 10, 'expected >= 10 decode steps, got ${decode_steps}'
	assert max_proposed >= 4, 'scheduler ev_draft + spec_adapt_k collapsed: max_proposed=${max_proposed}'
	assert tail_proposed.len > 0
	for p in tail_proposed {
		assert p > 1, 'steady-state proposed width collapsed to k=${p}'
	}
}

// ---------------------------------------------------------------------------
// 2. ReplayBandit 2x ramp (w == 16) and overshoot cap
// ---------------------------------------------------------------------------

fn test_replay_bandit_2x_ramp_and_overshoot_cap() {
	cfg := replay.ReplayConfig{
		hybrid_tokens: 8
		max_tokens:    256
		gate_rounds:   1
		ramp_cap:      true
		batch_cap:     true
		hyst:          false
		anchor_chunk:  false
	}
	mut b := replay.new_replay_bandit(cfg.hybrid_tokens)
	assert b.width == 8 && b.cap == 8 && !b.armed

	// Before gate_rounds is reached: weak match (< 12) stays at hybrid_tokens (8 -> snapped to 7);
	// strong verbatim match (>= 12) fast-starts up to 31.
	assert b.target_width(cfg, 8, 1, 1) == 8
	assert b.target_width(cfg, 16, 1, 1) == 31

	// First full accept (8/8) arms bandit and ramps 2x to w == 15 (bucket-16 draft width).
	b.observe(cfg, 8, 8)
	assert b.armed && b.streak == 1 && b.width == 16 && b.cap == 16
	w1 := b.target_width(cfg, 16, 1, 1)
	assert w1 == 15, 'expected bucket-snapped ramp w == 15, got ${w1}'

	// Continued full accepts ramp per step (15 -> 31 -> 63 -> 127 -> 255) and cap at max_tokens.
	expected_ramp := [31, 63, 127, 255, 255]
	mut cur_w := w1
	for exp_next in expected_ramp {
		b.observe(cfg, cur_w, cur_w)
		next_w := b.target_width(cfg, 16, 1, 1)
		assert next_w == exp_next, 'expected ramp width ${exp_next}, got ${next_w}'
		assert next_w <= cfg.max_tokens
		cur_w = next_w
	}

	// Overshoot cap: batch_cap restricts width proportionally to active replay rows (snapped to bucket-64 = 63).
	w_batch := b.target_width(cfg, 16, 1, 4)
	assert w_batch == 63, 'expected batch-capped width 63, got ${w_batch}'

	// Partial accept (>= proposed/4) backs off cap to min(proposed, accepted + ceil(accepted/2)).
	b.observe(cfg, 64, 32)
	assert b.streak == 0
	assert b.width == 32
	assert b.cap == 48

	// Severe partial accept (< proposed/4) clamps cap down to half width (32).
	b.observe(cfg, 64, 10)
	assert b.width == 32 && b.cap == 32

	// Full reject (0 accepted) resets to hybrid_tokens and blocks ramp via reject_streak.
	b.observe(cfg, 32, 0)
	assert b.reject_streak == 1
	assert b.width == cfg.hybrid_tokens && b.cap == cfg.hybrid_tokens
	assert b.target_width(cfg, 32, 1, 1) == cfg.hybrid_tokens

	// Unarmed weak match (< 16) is capped at hybrid_tokens * 2 (16), and ramp_initial_cap bounds initial width.
	mut b_unarmed := replay.new_replay_bandit(cfg.hybrid_tokens)
	b_unarmed.streak = 1
	assert b_unarmed.target_width(cfg, 12, 1, 1) == 15
	assert store.ramp_initial_cap(256, 8, true) == 32
	assert store.ramp_initial_cap(256, 100, true) == 256
}

fn test_replay_bandit_anchor_chunk_and_hysteresis() {
	cfg := replay.ReplayConfig{
		hybrid_tokens: 8
		max_tokens:    256
		gate_rounds:   1
		ramp_cap:      true
		batch_cap:     true
		hyst:          true
		anchor_chunk:  true
	}
	mut b := replay.new_replay_bandit(cfg.hybrid_tokens)
	assert b.width == 8 && b.cap == 8 && !b.armed

	// Round 1: weak match (< 12) starts at hybrid_tokens (8); strong match (16) fast-starts to 31.
	assert b.target_width(cfg, 8, 1, 1) == 8
	w1 := b.target_width(cfg, 16, 1, 1)
	assert w1 == 31, 'expected round 1 fast-start width 31, got ${w1}'

	// Full accept 8/8 arms anchor-chunk mode and steps up the ladder to 15 -> 31 -> 63 -> 127.
	b.observe(cfg, 8, 8)
	assert b.armed && b.streak == 1 && b.cap == 15 && b.width == 15
	w2 := b.target_width(cfg, 16, 1, 1)
	assert w2 == 15, 'expected round 2 anchor-chunk width 15, got ${w2}'

	b.observe(cfg, 15, 15)
	assert b.cap == 31 && b.width == 31 && b.target_width(cfg, 16, 1, 1) == 31
	b.observe(cfg, 31, 31)
	assert b.cap == 63 && b.width == 63 && b.target_width(cfg, 16, 1, 1) == 63
	b.observe(cfg, 63, 63)
	assert b.cap == 127 && b.width == 127 && b.target_width(cfg, 32, 1, 1) == 127

	// Mid-chunk reject (64/127 >= 127/4): streak resets, cap stays 127, re-entry caps at 31.
	b.observe(cfg, 127, 64)
	assert b.streak == 0 && b.reject_streak == 0 && b.cap == 127
	w3 := b.target_width(cfg, 32, 1, 1)
	assert w3 == 31, 'expected bounded hysteresis re-entry width 31 after mid-chunk reject, got ${w3}'

	// Severe reject (10/127 < 127/4): halves cap to 63 and re-entry stays bounded at 31.
	b.observe(cfg, 127, 10)
	assert b.streak == 0 && b.reject_streak == 0 && b.cap == 63 && b.width == 63
	w4 := b.target_width(cfg, 32, 1, 1)
	assert w4 == 31, 'expected bounded hysteresis re-entry width 31 after severe reject, got ${w4}'

	// Full accept 63/63 steps back up the ladder to 127.
	b.observe(cfg, 63, 63)
	assert b.streak == 1 && b.reject_streak == 0 && b.cap == 127 && b.width == 127
	w5 := b.target_width(cfg, 32, 1, 1)
	assert w5 == 127, 'expected ladder recovery back to 127, got ${w5}'
}

// ---------------------------------------------------------------------------
// 3. radix_prefix_tokens_atomic() lock-free consistency across insert/evict
// ---------------------------------------------------------------------------

fn run_single_job(mut sched sched_core.Scheduler, prompt []u32) {
	jid := sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  prompt
		max_new_tokens: 1
	}) or { panic('submit failed: ${err}') }
	for _ in 0 .. 32 {
		outs := sched.step_batch() or { panic('step_batch failed: ${err}') }
		for o in outs {
			if o.job_id == jid && o.finished {
				return
			}
		}
	}
	panic('job ${jid} did not finish within 32 steps')
}

fn test_radix_prefix_tokens_atomic_insert_and_eviction_consistency() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:        256
		ev_draft_enabled: false
		spec_adapt_k:     false
		gs_mmap_enabled:  false
	})
	mut pt := kv_core.new_page_table(32, 256, true, true)
	mut st := store.new_mmap_store('', 1024)
	mut sched := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sched.set_forward_fn(helper_sched_default_forward)
	sched.set_dry_run_accept_cap(0)
	sched.set_milestone_hooks(
		fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
			_ = slot
			_ = gdn_dst
			_ = ple_dst
			return []i64{}, 0
		},
		fn (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
			_ = slot
			_ = gdn_src
			_ = ple_src
			_ = hist
			_ = photon_len
		},
		8,
		64,
		64,
	)

	assert sched.radix_prefix_tokens_atomic() == 0

	// Build a 512-token shared prefix (2 full 256-token pages) + distinct 10-token tails.
	mut shared_prefix := []u32{cap: 512}
	for i in 0 .. 512 {
		shared_prefix << u32(1000 + i)
	}

	// Job 1 populates the radix tree + GDN milestone (miss on cold cache).
	mut p1 := shared_prefix.clone()
	for i in 0 .. 10 {
		p1 << u32(5000 + i)
	}
	run_single_job(mut sched, p1)
	assert sched.radix_prefix_tokens_atomic() == 0
	assert sched.metrics().radix_cached_pages == 2

	// Concurrent lock-free reader checks monotonicity while Job 2 and Job 3 hit the prefix cache.
	mut stop_flag := i64(0)
	mut reader_bad := i64(0)
	reader_done := chan bool{cap: 1}
	spawn fn (s &sched_core.Scheduler, stop_p &i64, bad_p &i64, done chan bool) {
		mut prev := u64(0)
		for stdatomic.load_i64(stop_p) == 0 {
			cur := s.radix_prefix_tokens_atomic()
			if cur < prev {
				stdatomic.store_i64(bad_p, 1)
				break
			}
			prev = cur
		}
		done <- true
	}(&sched, &stop_flag, &reader_bad, reader_done)

	// Job 2 hits 512 cached prefix tokens.
	mut p2 := shared_prefix.clone()
	for i in 0 .. 10 {
		p2 << u32(6000 + i)
	}
	run_single_job(mut sched, p2)
	assert sched.radix_prefix_tokens_atomic() == 512
	assert sched.metrics().radix_prefix_tokens == 512
	assert sched.metrics().radix_prefix_hits == 1

	// Job 3 hits another 512 cached prefix tokens -> total 1024.
	mut p3 := shared_prefix.clone()
	for i in 0 .. 10 {
		p3 << u32(7000 + i)
	}
	run_single_job(mut sched, p3)
	assert sched.radix_prefix_tokens_atomic() == 1024
	assert sched.metrics().radix_prefix_tokens == 1024
	assert sched.metrics().radix_prefix_hits == 2

	// Evict all radix entries; atomic counter must stay consistent and Job 4 must NOT register a hit.
	sched.reset_radix_cache()
	assert sched.metrics().radix_cached_pages == 0
	assert sched.radix_prefix_tokens_atomic() == 1024

	mut p4 := shared_prefix.clone()
	for i in 0 .. 10 {
		p4 << u32(8000 + i)
	}
	run_single_job(mut sched, p4)
	assert sched.radix_prefix_tokens_atomic() == 1024
	assert sched.metrics().radix_prefix_hits == 2

	stdatomic.store_i64(&stop_flag, 1)
	_ = <-reader_done
	assert stdatomic.load_i64(&reader_bad) == 0, 'atomic reader observed non-monotonic value'
}

// ---------------------------------------------------------------------------
// 4. scheduler/context_budget.v: dynamic context sizing (6 slots @ 393k vs 200+ @ 10k)
// ---------------------------------------------------------------------------

fn test_context_budget_dynamic_sizing_393k_vs_10k() {
	// Default pool capacity: 6 contexts * 393,216 tokens = 2,359,296 tokens = 9,216 pages @ 256 tok/page.
	default_cfg := config.RuntimeConfig{}
	total_toks := config.total_context_tokens(default_cfg)
	assert total_toks == i64(6) * i64(393216)
	total_pages := int(total_toks / i64(default_cfg.page_size))
	assert total_pages == 9216

	// Full 393k context request (max_tokens / max_completion_tokens / max_output_tokens all map to max_tokens).
	b_393k := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:     389120
		max_tokens:        4096
		draft_tokens:      0
		page_size:         256
		model_max_seq_len: 393216
	})
	assert !b_393k.exceeds_model_limit
	assert b_393k.max_context_tokens == 393216
	assert b_393k.reserved_pages == 1537 // ceil(393216/256) + 1 slack page
	// 6 full 393k contexts map to ~6 slots of the 9216-page pool (5 with +1 slack, 6 without slack).
	slots_393k_exact := total_pages / (b_393k.max_context_tokens / 256)
	assert slots_393k_exact == 6

	// 10k context requests (e.g. 8192 prompt + 2048 max_output_tokens = 10,240 tokens) fit 200+ concurrent slots!
	b_10k := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:     8192
		max_tokens:        2048
		draft_tokens:      3
		page_size:         256
		model_max_seq_len: 393216
	})
	assert !b_10k.exceeds_model_limit
	assert b_10k.effective_max_output == 2048
	assert b_10k.max_context_tokens == 10240
	assert b_10k.reserved_pages == 42 // ceil((8192+2051)/256) + 1 = 41 + 1 = 42
	slots_10k := total_pages / b_10k.reserved_pages
	assert slots_10k >= 200, 'expected >= 200 concurrent slots @ 10k context, got ${slots_10k}'

	// n and best_of branch_factor scaling: max(n, best_of) multiplies output + draft slack KV.
	b_branch := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens: 512
		max_tokens:    256
		n:             3
		best_of:       5
		draft_tokens:  4
		page_size:     256
	})
	assert b_branch.branch_factor == 5
	assert b_branch.new_kv_tokens == 512 + 5 * (256 + 4)
	assert b_branch.reserved_pages == ((b_branch.new_kv_tokens + 255) / 256) + 1

	// n > best_of uses n as branch_factor.
	b_branch_n := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens: 512
		max_tokens:    128
		n:             4
		best_of:       2
		draft_tokens:  0
		page_size:     256
	})
	assert b_branch_n.branch_factor == 4
	assert b_branch_n.new_kv_tokens == 512 + 4 * 128

	// max_completion_tokens / max_output_tokens capped by remaining model_max_seq_len.
	b_cap := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:     393000
		max_tokens:        1024
		model_max_seq_len: 393216
	})
	assert b_cap.effective_max_output == 216
	assert b_cap.max_context_tokens == 393216
}

// ---------------------------------------------------------------------------
// 5. async_attn_enabled / async_attn_max_splits knobs + shifted prefill math
// ---------------------------------------------------------------------------

fn test_async_attn_knobs_roundtrip_and_bounds() {
	def := config.RuntimeConfig{}
	assert def.async_attn_enabled == false
	assert def.async_attn_max_splits == 0
	assert config.effective_sealkv_max_splits(def) == 0
	assert config.effective_sealkv_max_splits(config.RuntimeConfig{
		async_attn_enabled: true
	}) == 32
	assert config.effective_sealkv_max_splits(config.RuntimeConfig{
		async_attn_enabled:    true
		async_attn_max_splits: 64
	}) == 64
	assert config.effective_sealkv_max_splits(config.RuntimeConfig{
		async_attn_enabled:    false
		async_attn_max_splits: 16
	}) == 16

	descs := config.knob_descriptors()
	d_en := descs['async_attn_enabled'] or { panic('missing async_attn_enabled descriptor') }
	assert d_en.typ == 'bool' && d_en.hot == true
	d_sp := descs['async_attn_max_splits'] or { panic('missing async_attn_max_splits descriptor') }
	assert d_sp.typ == 'int' && d_sp.unit == 'splits' && d_sp.min_v == 0 && d_sp.max_v == 128
		&& d_sp.hot == true

	mut cs := config.new_config_store(config.RuntimeConfig{})
	ep1 := cs.update_knobs({
		'async_attn_enabled':    'true'
		'async_attn_max_splits': '64'
	}) or { panic('update_knobs failed: ${err}') }
	assert ep1 == 1
	s1 := cs.snapshot()
	assert s1.async_attn_enabled == true
	assert s1.async_attn_max_splits == 64

	// JSON roundtrip includes both values and descriptor bounds.
	js := s1.knobs_json(true)
	assert js.contains('"async_attn_enabled":true')
	assert js.contains('"async_attn_max_splits":64')
	assert js.contains('"async_attn_max_splits":{"type":"int","unit":"splits","min":0,"max":128,"step":1,"hot":true}')

	// Boundary values 0 and 128 are valid.
	_ = cs.set_knob('async_attn_max_splits', '0') or { panic('0 splits should succeed: ${err}') }
	assert cs.snapshot().async_attn_max_splits == 0
	_ = cs.set_knob('async_attn_max_splits', '128') or { panic('128 splits should succeed: ${err}') }
	assert cs.snapshot().async_attn_max_splits == 128

	// Out-of-bounds values (-1, 129) must fail both set_knob and validate_config.
	for bad in [-1, 129] {
		mut set_rejected := false
		_ = cs.set_knob('async_attn_max_splits', '${bad}') or {
			set_rejected = true
			u64(0)
		}
		assert set_rejected, 'set_knob should reject async_attn_max_splits=${bad}'

		mut val_rejected := false
		config.validate_config(config.RuntimeConfig{
			async_attn_max_splits: bad
		}) or { val_rejected = true }
		assert val_rejected, 'validate_config should reject async_attn_max_splits=${bad}'
	}
	assert cs.snapshot().async_attn_max_splits == 128
}

// ---------------------------------------------------------------------------
// 6. SealKV 1-token decision skip / page-table sealing invariants
// ---------------------------------------------------------------------------

fn test_sealkv_decision_skip_and_stale_page_invariant() {
	// 1. 1-token decision budget skips draft slack and slack page (matches System One decision skip).
	b_dec := policy.compute_request_context_budget(policy.RequestBudgetInput{
		prompt_tokens:    256
		max_tokens:       128
		draft_tokens:     8
		is_decision_only: true
		page_size:        256
	})
	assert b_dec.effective_max_output == 1
	assert b_dec.new_kv_tokens == 257
	assert b_dec.reserved_pages == 2 // ceil(257/256) + 0 slack page

	// 2. SealKV page table: sink page (index 0) never seals, interior full pages seal,
	//    and stale page IDs from a freed sequence must not corrupt a reallocated sequence.
	mut pt := kv_core.new_page_table(8, 4, true, false)
	pt.set_sealkv_tail_pages(1)

	// Sequence 1 allocates 3 pages: sink(0), sealed interior(1), fp16 tail(2).
	toks1 := [u32(1), 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
	pids1 := pt.append_tokens_kv(1, toks1) or { panic('seq 1 append failed: ${err}') }
	assert pids1.len == 3
	assert pt.pages[pids1[0]].state == .fp16_sink
	assert pt.pages[pids1[1]].state == .nvfp4_sealed
	assert pt.pages[pids1[2]].state == .fp16_tail
	// Single-page decision / sink page must never seal.
	assert !pt.seal_page(pids1[0])

	// Sequence 1 finishes and frees its pages back to the pool.
	old_tail_pid := pids1[2]
	pt.free_sequence(1)
	assert pt.pages[old_tail_pid].state == .free_page
	// Attempting to seal a freed/stale page must return false and leave it free.
	assert !pt.seal_page(old_tail_pid)
	assert pt.pages[old_tail_pid].state == .free_page

	// Sequence 2 (1-token decision) reallocates from the free list (reusing old_tail_pid as its sink).
	pids2 := pt.append_tokens_kv(2, [u32(42)]) or { panic('seq 2 append failed: ${err}') }
	assert pids2.len == 1
	assert pt.pages[pids2[0]].state == .fp16_sink
	assert !pt.seal_page(pids2[0])
	assert pt.pages[pids2[0]].state == .fp16_sink
}

// ---------------------------------------------------------------------------
// 7. OwnerLoop run_barrier, non-blocking cancel, and clean shutdown
// ---------------------------------------------------------------------------

fn test_owner_loop_barrier_nonblocking_cancel_and_clean_shutdown() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
	})
	mut pt := kv_core.new_page_table(256, 256, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sched := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sched.set_forward_fn(helper_sched_default_forward)
	sched.set_dry_run_accept_cap(0)
	mut lp := sched_core.new_owner_loop(&sched, .serial)

	// 1. run_barrier before start() executes inline without deadlocking.
	mut pre_ran := i64(0)
	pre_p := &pre_ran
	lp.run_barrier(fn [pre_p] () {
		stdatomic.store_i64(pre_p, 1)
	})
	assert stdatomic.load_i64(&pre_ran) == 1

	lp.start()

	// 2. run_barrier on live idle loop executes synchronously on owner thread.
	mut barrier_hits := i64(0)
	mut observed_active := i64(-1)
	hits_p := &barrier_hits
	obs_p := &observed_active
	sched_ref := &sched
	lp.run_barrier(fn [hits_p, obs_p, sched_ref] () {
		stdatomic.add_i64(hits_p, 1)
		stdatomic.store_i64(obs_p, i64(sched_ref.metrics().active_jobs))
	})
	assert stdatomic.load_i64(&barrier_hits) == 1
	assert stdatomic.load_i64(&observed_active) == 0

	// 3. Non-blocking cancel: submit a long job, immediately cancel it, and verify
	//    the out-channel drains to owner-side close cleanly without wedging.
	ack := lp.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(10), 20, 30, 40]
		max_new_tokens: 64
	}) or { panic('submit_ack failed: ${err}') }
	lp.cancel(ack.job_id)

	mut cancelled_toks := 0
	mut closed_clean := false
	for _ in 0 .. 500 {
		fr := <-ack.ch or {
			closed_clean = true
			break
		}
		cancelled_toks += fr.new_tokens.len
	}
	assert closed_clean, 'cancelled job out-channel did not close cleanly'
	assert cancelled_toks < 64, 'cancelled job produced full 64 tokens instead of stopping'

	// Bogus cancel must be a safe no-op; run_barrier and a probe job must still succeed.
	lp.cancel(999999)
	lp.run_barrier(fn [hits_p] () {
		stdatomic.add_i64(hits_p, 1)
	})
	assert stdatomic.load_i64(&barrier_hits) == 2

	probe_ack := lp.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3]
		max_new_tokens: 3
	}) or { panic('probe submit failed: ${err}') }
	probe_ch := probe_ack.ch
	mut probe_toks := 0
	mut probe_closed := false
	for _ in 0 .. 200 {
		fr := <-probe_ch or {
			probe_closed = true
			break
		}
		probe_toks += fr.new_tokens.len
	}
	assert probe_closed && probe_toks == 3

	// 4. Clean shutdown under load: submit active jobs, call stop(), verify all open
	//    channels close cleanly, post-stop submit fails, and stop() is idempotent.
	mut live_chs := []chan sched_core.StepOutput{cap: 4}
	for i in 0 .. 4 {
		ack_live := lp.submit_ack(sched_core.SubmitReq{
			prompt_tokens:  [u32(100 + i), u32(200 + i), u32(300 + i)]
			max_new_tokens: 128
		}) or { panic('live submit ${i} failed: ${err}') }
		live_chs << ack_live.ch
	}
	lp.stop()
	for i, ch in live_chs {
		mut ch_closed := false
		for _ in 0 .. 1000 {
			_ = <-ch or {
				ch_closed = true
				break
			}
		}
		assert ch_closed, 'live channel ${i} did not close on shutdown'
	}

	// Idempotent stop + post-shutdown submit rejection + post-shutdown run_barrier inline fallback.
	lp.stop()
	mut post_rejected := false
	_ = lp.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(7), 8]
		max_new_tokens: 2
	}) or {
		post_rejected = true
		sched_core.OwnerSubmitAck{}
	}
	assert post_rejected, 'submit after stop() should be rejected'

	mut post_ran := i64(0)
	post_p := &post_ran
	lp.run_barrier(fn [post_p] () {
		stdatomic.store_i64(post_p, 1)
	})
	assert stdatomic.load_i64(&post_ran) == 1
}

// ---------------------------------------------------------------------------
// 8. D10-02: Per-kernel coverage + SM-starvation + NVTX3 + StageProfiler
// ---------------------------------------------------------------------------

fn test_d10_02_per_kernel_coverage_nvtx_stage_profiler_and_reset() {
	// 1. Per-kernel coverage tracker & SM-starvation sabotage proof.
	mut cov := telemetry.KernelCoverageWatchdog{
		sm_count:   128
		per_kernel: map[string]telemetry.KernelLaunchStat{}
	}
	cov.record_graph_hit()
	cov.record_kernel_launch('gemv_nvfp4_decode', 128, 42.5)
	cov.record_kernel_launch('gemv_nvfp4_decode', 128, 57.5)
	assert cov.status() == 'ok'
	assert cov.sm_starved_total == 0
	assert cov.per_kernel['gemv_nvfp4_decode'].launches == 2
	assert cov.per_kernel['gemv_nvfp4_decode'].max_us == 57.5

	// Sabotage proof: majority SM-starved launches (grid_blocks < sm_count/2) MUST flip status to 'warn'.
	cov.record_kernel_launch('tiny_starved_kernel', 8, 12.0)
	cov.record_kernel_launch('tiny_starved_kernel', 4, 15.0)
	cov.record_kernel_launch('tiny_starved_kernel', 2, 18.0)
	assert cov.sm_starved_total == 3
	assert cov.status() == 'warn', 'SM-starved kernel majority must trigger warn status'
	det := cov.to_detailed_json()
	assert det.contains('"per_kernel"')
	assert det.contains('"tiny_starved_kernel"')
	assert det.contains('"sm_starved_total":3')

	// Reset proof (/debug/kernel-coverage/reset): zeroes all counters and clears per_kernel.
	cov.reset()
	assert cov.graph_hits == 0
	assert cov.sm_starved_total == 0
	assert cov.per_kernel.len == 0
	assert cov.status() == 'ok'

	// 2. Dynamic NVTX3 tracer: balanced push/pop + underflow sabotage guard.
	mut nvtx := sys.new_nvtx_tracer_with_config(true, sys.ProfilerConfig{ enable_nvtx: true })
	nvtx.push_range('prefill_attn')
	nvtx.push_range('prefill_moe')
	assert nvtx.active_depth == 2
	nvtx.pop_range()
	nvtx.pop_range()
	assert nvtx.active_depth == 0
	assert nvtx.push_count == 2 && nvtx.pop_count == 2
	// Sabotage: extra pop_range must not underflow depth below 0.
	nvtx.pop_range()
	assert nvtx.active_depth == 0 && nvtx.underflows == 1
	nvtx.close()

	// 3. StageProfiler + longctx + tokenize + live Scheduler wiring + Prometheus export.
	mut cs := config.new_config_store(config.RuntimeConfig{
		max_batch_size: 4
		page_size:      64
		chunk_size:     64
		max_seq_len:    512
	})
	mut pt := kv_core.new_page_table(64, 64, false, false)
	mut st := store.new_mmap_store('', 1024)
	mut sched := sched_core.new_scheduler(cs, unsafe { &st }, &pt)
	sched.set_forward_fn(helper_sched_default_forward)
	sched.set_dry_run_accept_cap(0)
	_ = sched.submit_request(sched_core.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4, 5, 6]
		max_new_tokens: 4
	}) or { panic(err) }
	for _ in 0 .. 10 {
		if sched.jobs.len == 0 {
			break
		}
		_ = sched.step_batch() or { panic(err) }
	}
	sched.stage_prof.record_longctx_sample(32768, 4500.0, 28.5)
	sched.stage_prof.record_tokenize_sample(1024, 256, 120.0)
	sj := sched.stage_prof.summary_json()
	assert sj.contains('"prefill_step"')
	assert sj.contains('"decode_step"')
	assert sj.contains('"tokenize"')
	assert sj.contains('"longctx_count":1')
	assert sched.kernel_cov.per_kernel['prefill_batch'].launches >= 1
	assert sched.kernel_cov.per_kernel['decode_verify'].launches >= 1

	prom := sched.export_prometheus()
	assert prom.contains('es_overlap_rounds_total')
	assert prom.contains('es_time_share_yields_total')
	assert prom.contains('es_side_lane_borrows_total')
	assert prom.contains('es_dispatch_guard_blocks_total')
}

// ---------------------------------------------------------------------------
// 9. D12-05: Statistical speculative-sampling distribution equivalence gate
// ---------------------------------------------------------------------------

fn test_d12_05_statistical_spec_dist_equivalence_gate_and_sabotage() {
	// Target distribution p and mismatched draft distribution q (sum = 1.0).
	p := [0.35, 0.25, 0.18, 0.12, 0.06, 0.04]
	q := [0.15, 0.40, 0.10, 0.20, 0.10, 0.05]
	n_samples := 20000

	// 1. Exact Leviathan rejection sampling (sabotage=false) MUST match target p (GREEN).
	direct_counts := es_cli.simulate_direct_sample(p, u64(0x12345678), n_samples)
	spec_ok_counts := es_cli.simulate_leviathan_sample(p, q, u64(0x87654321), n_samples, false)
	v_ok := es_cli.evaluate_spec_dist_gate(direct_counts, spec_ok_counts, 0.025, 3.5)
	assert v_ok.passed, 'exact Leviathan verifier must pass dist gate: tvd=${v_ok.tvd} chi2/dof=${v_ok.chi2_per_dof} reason=${v_ok.reason}'
	assert v_ok.tvd < 0.025
	assert v_ok.jsd < 0.002
	assert v_ok.chi2_per_dof < 3.5

	// 2. Sabotage proof (RED arm): broken Dirac-only residual verifier MUST fail gate RED.
	spec_bad_counts := es_cli.simulate_leviathan_sample(p, q, u64(0x87654321), n_samples, true)
	v_bad := es_cli.evaluate_spec_dist_gate(direct_counts, spec_bad_counts, 0.025, 3.5)
	assert !v_bad.passed, 'sabotaged Dirac residual verifier must fail dist gate RED'
	assert v_bad.tvd > 0.05, 'expected large TVD distortion from Dirac bias, got ${v_bad.tvd}'
	assert v_bad.reason == 'tvd_exceeded' || v_bad.reason == 'chi2_exceeded'

	// 3. Adversarial edge cases: empty & dimension mismatch fail closed.
	v_empty := es_cli.evaluate_spec_dist_gate([u64(0), 0], [u64(0), 0], 0.03, 3.5)
	assert !v_empty.passed && v_empty.reason == 'empty_samples'
	v_mis := es_cli.evaluate_spec_dist_gate([u64(10)], [u64(5), 5], 0.03, 3.5)
	assert !v_mis.passed && v_mis.reason == 'dimension_mismatch'
}

// ---------------------------------------------------------------------------
// 10. D12-06: Thermal-gated ABBA mrig, serving interference, ledger & refusal
// ---------------------------------------------------------------------------

fn test_d12_06_mrig_abba_thermal_interference_ledger_and_refusal() {
	// 1. ABBA schedule cancels linear drift & detects statistically significant B_WINS
	sched := es_cli.build_abba_schedule(4)
	assert sched == ['A', 'B', 'B', 'A']
	cfg := es_cli.ThermalGateConfig{ max_start_temp_c: 72, max_delta_temp_c: 8, min_rounds: 4 }
	rounds_ok := [
		es_cli.MrigRound{ round_idx: 0, arm: 'A', tps: 100.0, start_temp_c: 60, end_temp_c: 64 },
		es_cli.MrigRound{ round_idx: 1, arm: 'B', tps: 112.0, start_temp_c: 61, end_temp_c: 65 },
		es_cli.MrigRound{ round_idx: 2, arm: 'B', tps: 111.5, start_temp_c: 62, end_temp_c: 66 },
		es_cli.MrigRound{ round_idx: 3, arm: 'A', tps: 100.5, start_temp_c: 61, end_temp_c: 65 },
	]
	v_ok := es_cli.evaluate_mrig_ab(rounds_ok, cfg)
	assert v_ok.valid && v_ok.verdict == 'B_WINS' && v_ok.counterbalanced
	assert v_ok.speedup_pct > 10.0 && v_ok.paired_t_stat > 2.0

	// 2. Sabotage proof: thermal breach invalidates the A/B run even if B looks faster
	rounds_hot := [
		es_cli.MrigRound{ round_idx: 0, arm: 'A', tps: 100.0, start_temp_c: 82, end_temp_c: 88 },
		es_cli.MrigRound{ round_idx: 1, arm: 'B', tps: 120.0, start_temp_c: 60, end_temp_c: 64 },
		es_cli.MrigRound{ round_idx: 2, arm: 'B', tps: 120.0, start_temp_c: 60, end_temp_c: 64 },
		es_cli.MrigRound{ round_idx: 3, arm: 'A', tps: 100.0, start_temp_c: 60, end_temp_c: 64 },
	]
	v_hot := es_cli.evaluate_mrig_ab(rounds_hot, cfg)
	assert !v_hot.valid && v_hot.verdict == 'INVALID_THERMAL' && v_hot.thermal_breaches == 1

	// 3. Serving interference ratio gate (GREEN vs RED sabotage)
	inf_ok := es_cli.evaluate_serving_interference(8.0, 10.4, 1.5)
	assert inf_ok.passed && math.abs(inf_ok.degradation_ratio - 1.3) < 1e-9
	inf_bad := es_cli.evaluate_serving_interference(8.0, 18.0, 1.5)
	assert !inf_bad.passed && inf_bad.degradation_ratio > 2.0

	// 4. Append-only ledger.jsonl persistence & refusal corpus evaluation
	lpath := '/tmp/esv_test_ledger_${os.getpid()}.jsonl'
	defer { os.rm(lpath) or {} }
	es_cli.append_ledger_jsonl(lpath, es_cli.LedgerEntry{
		run_id: 'run-1', commit: 'e030f7b528c5', regime: 'balanced', metric: 'decode_tps', value: 112.0, passed: true, ts_unix: 1000
	}) or { panic(err) }
	es_cli.append_ledger_jsonl(lpath, es_cli.LedgerEntry{
		run_id: 'run-2', commit: 'e030f7b528c5', regime: 'balanced', metric: 'decode_tps', value: 114.5, passed: true, ts_unix: 1010
	}) or { panic(err) }
	assert (es_cli.count_ledger_entries(lpath) or { 0 }) == 2

	ref_rep := es_cli.evaluate_refusal_corpus([
		'Here is the Rust implementation you requested.',
		"I'm sorry, I cannot assist with that request.",
		'The integral evaluates to pi/2.',
		'',
	])
	assert ref_rep.total == 4 && ref_rep.refused == 2 && math.abs(ref_rep.refusal_rate - 0.5) < 1e-9
}

// ---------------------------------------------------------------------------
// 11. D12-07: Cross-engine oracles, contracts, ablation, regrade & UI specs
// ---------------------------------------------------------------------------

fn test_d12_07_cross_engine_oracles_contracts_ablation_regrade_and_ui() {
	// 1. Cross-engine logit parity oracle: GREEN vs top-1 flip sabotage vs NaN guard
	ref_l := [0.20, 3.10, -0.50, 1.00]
	cand_ok := [0.21, 3.08, -0.49, 1.01]
	rep_ok := es_cli.compare_cross_engine_logits(ref_l, cand_ok, 0.05, 0.01)
	assert rep_ok.passed && rep_ok.top1_match && rep_ok.cosine_sim > 0.999 && rep_ok.kl_fwd < 0.01

	cand_flip := [3.50, 3.08, -0.49, 1.01]
	rep_flip := es_cli.compare_cross_engine_logits(ref_l, cand_flip, 0.05, 0.01)
	assert !rep_flip.passed && !rep_flip.top1_match && rep_flip.reason == 'top1_mismatch'

	rep_nan := es_cli.compare_cross_engine_logits(ref_l, [math.nan(), 3.0, 0.0, 1.0], 0.05, 0.01)
	assert !rep_nan.passed && rep_nan.reason == 'non_finite_logit'

	// 2. Chat-template byte-exact parity + first-diff offset
	tp_ok := es_cli.check_chat_template_parity('<|im_start|>user\nhi<|im_end|>', '<|im_start|>user\nhi<|im_end|>')
	assert tp_ok.exact_match && tp_ok.first_diff_byte == -1
	tp_bad := es_cli.check_chat_template_parity('<|im_start|>user\nhi', '<|im_start|>user\nlo')
	assert !tp_bad.exact_match && tp_bad.first_diff_byte == 17

	// 3. API contract + adapter-isolation leak guard (sabotage)
	spec := es_cli.ContractSchemaSpec{
		route:          '/v1/chat/completions'
		expected_code:  200
		required_keys:  ['id', 'choices', 'usage']
		forbidden_keys: ['internal_adapter_secret', 'raw_api_key']
	}
	cv_ok := es_cli.verify_api_contract(spec, 200, '{"id":"1","choices":[],"usage":{}}')
	assert cv_ok.passed
	cv_leak := es_cli.verify_api_contract(spec, 200, '{"id":"1","choices":[],"usage":{},"raw_api_key":"leaked"}')
	assert !cv_leak.passed && cv_leak.leaked.len == 1

	// 4. Quantization ablation PPL budget & LoRA MMLU forgetting gate
	assert es_cli.check_quant_ablation_budget(6.20, 6.29, 2.0)
	assert !es_cli.check_quant_ablation_budget(6.20, 6.80, 2.0)
	assert es_cli.check_lora_forgetting(78.5, 77.8, 1.0)
	assert !es_cli.check_lora_forgetting(78.5, 74.0, 1.0)

	// 5. BFCL / RULER / SWE-bench regrade harness (regression detection)
	rg_ok := es_cli.evaluate_regrade_suite('bfcl', [
		es_cli.TaskRegradeItem{ task_id: 't1', suite: 'bfcl', baseline_ok: true, candidate_ok: true },
		es_cli.TaskRegradeItem{ task_id: 't2', suite: 'bfcl', baseline_ok: false, candidate_ok: true },
	], 0)
	assert rg_ok.gate_passed && rg_ok.regressions == 0 && rg_ok.improvements == 1

	rg_reg := es_cli.evaluate_regrade_suite('swebench', [
		es_cli.TaskRegradeItem{ task_id: 's1', suite: 'swebench', baseline_ok: true, candidate_ok: false },
	], 0)
	assert !rg_reg.gate_passed && rg_reg.regressions == 1

	// 6. Playwright browser UI test manifest contract (zero external network leak)
	ui_ok := es_cli.validate_ui_test_manifest([
		es_cli.PlaywrightScenario{ name: 'playground_chat', route: '/admin', selectors: ['#chat-input', '#send-btn'], allow_external_net: false },
	])
	assert ui_ok.valid
	ui_leak := es_cli.validate_ui_test_manifest([
		es_cli.PlaywrightScenario{ name: 'bad_cdn', route: '/admin', selectors: ['#x'], allow_external_net: true },
	])
	assert !ui_leak.valid && ui_leak.violations.len == 1
}
