// Scope: Behavioral tests for default-off scheduler efficiency knobs from runtime_config.
// Targets: factorspec_fast_forward, spec_tree_enabled, sparse_spec_enabled, batch_spec_enabled, prefix_wait_ms.
// Invariants: scheduler wires flags into live policy; sparse_spec hot-toggle updates SpecPvPolicy; batch-spec suppression counters and batched forward lanes match flag/draft/gdn state; prefix parking honors scheduler prefix_wait_ms with 250ms fallback.
// Roofline: host-only scheduling tests, O(jobs) per step, no device allocations.
module integration

import cognition.grammar
import cognition.policy
import config
import draft.store
import draft.template
import kv.core as kv_core
import scheduler.core
import time

fn new_flag_test_scheduler(cfg config.RuntimeConfig) (core.Scheduler, kv_core.PageTable, store.MmapStore) {
	mut cs := config.new_config_store(cfg)
	pt := kv_core.new_page_table(64, if cfg.page_size > 0 { cfg.page_size } else { 16 }, false, false)
	st := store.new_mmap_store('', 64)
	sched := core.new_scheduler(cs, &st, &pt)
	return sched, pt, st
}

fn test_factorspec_fast_forward_wiring_and_plan_enabled_vs_disabled() {
	mut cfg_off := config.RuntimeConfig{
		page_size:            256
		chunk_size:           64
		shared_chunk_size:      64
		max_batch_size:       4
		draft_mode:           'off'
		gs_mmap_enabled:      false
		uniprefill_keep_ratio: 1.0
		factorspec_fast_forward: false
	}
	mut sched_off, _, mut st_off := new_flag_test_scheduler(cfg_off)
	defer { st_off.close() }
	assert !sched_off.cognition_step_cfg.factorspec.enabled
	assert sched_off.cognition_step_cfg.factorspec.field_name == 'status'
	assert sched_off.cognition_step_cfg.factorspec.field_type == 'string'

	mut cfg_on := cfg_off
	cfg_on.factorspec_fast_forward = true
	mut sched_on, _, mut st_on := new_flag_test_scheduler(cfg_on)
	defer { st_on.close() }
	assert sched_on.cognition_step_cfg.factorspec.enabled
	assert sched_on.cognition_step_cfg.factorspec.field_name == 'status'
	assert sched_on.cognition_step_cfg.factorspec.field_type == 'string'

	// Enabled vs disabled must change real FactorSpec planning output on the same rules.
	rules := [
		grammar.RelationalConstraint{
			target_field: 'count'
			kind:         .const_val
			literal:      '7'
		},
	]
	plan_off := policy.plan_cognition_step(policy.CognitionStepConfig{
		factorspec: policy.CognitionFactorSpecConfig{
			enabled:    sched_off.cognition_step_cfg.factorspec.enabled
			rules:      rules
			field_name: 'count'
			field_type: 'integer'
		}
	}) or { panic(err) }
	assert plan_off.factorspec_draft == ''
	plan_on := policy.plan_cognition_step(policy.CognitionStepConfig{
		factorspec: policy.CognitionFactorSpecConfig{
			enabled:    sched_on.cognition_step_cfg.factorspec.enabled
			rules:      rules
			field_name: 'count'
			field_type: 'integer'
		}
	}) or { panic(err) }
	assert plan_on.factorspec_draft == '7'
}

fn test_spec_tree_enabled_wires_smart_tree_controller() {
	mut cfg_off := config.RuntimeConfig{
		page_size:             256
		chunk_size:            64
		shared_chunk_size:      64
		max_batch_size:        4
		draft_mode:            'off'
		gs_mmap_enabled:       false
		uniprefill_keep_ratio: 1.0
		spec_tree_enabled:     false
	}
	mut sched_off, _, mut st_off := new_flag_test_scheduler(cfg_off)
	defer { st_off.close() }
	assert !sched_off.smart_tree.enabled

	mut cfg_on := cfg_off
	cfg_on.spec_tree_enabled = true
	mut sched_on, _, mut st_on := new_flag_test_scheduler(cfg_on)
	defer { st_on.close() }
	assert sched_on.smart_tree.enabled
	// Restored default is true and surfaces as enabled.
	assert config.RuntimeConfig{}.spec_tree_enabled == true
}

fn test_sparse_spec_enabled_wires_policy_and_live_toggle_through_step() {
	mut cfg_off := config.RuntimeConfig{
		page_size:             256
		chunk_size:            64
		shared_chunk_size:      64
		max_batch_size:        4
		draft_mode:            'off'
		gs_mmap_enabled:       false
		uniprefill_keep_ratio: 1.0
		sparse_spec_enabled:   false
	}
	mut sched, _, mut st := new_flag_test_scheduler(cfg_off)
	defer { st.close() }
	assert !sched.spec_pv.enabled

	// Pure policy behavior: disabled always rejects partial verify; enabled gates seq_len
	// and full-verify interval (step 0 multiple of 8).
	off_policy := core.new_spec_pv_policy(false)
	assert !off_policy.should_use_partial_verify(1, 8192)
	on_policy := core.new_spec_pv_policy(true)
	assert !on_policy.should_use_partial_verify(1, 4095)
	assert on_policy.should_use_partial_verify(1, 4096)
	assert on_policy.should_use_partial_verify(7, 8192)
	assert !on_policy.should_use_partial_verify(8, 8192)
	assert !on_policy.should_use_partial_verify(0, 8192)
	mut no_interval := core.SpecPvPolicy{
		enabled:              true
		full_verify_interval: 0
		min_seq_len:          100
	}
	assert !no_interval.should_use_partial_verify(0, 99)
	assert no_interval.should_use_partial_verify(0, 100)

	// Live toggle: step_batch_with_cfg applies cfg.sparse_spec_enabled every step.
	sched.cfg_store.set_knob('sparse_spec_enabled', 'true') or { panic(err) }
	_ = sched.step_batch() or { panic(err) }
	assert sched.spec_pv.enabled
	sched.cfg_store.set_knob('sparse_spec_enabled', 'false') or { panic(err) }
	_ = sched.step_batch() or { panic(err) }
	assert !sched.spec_pv.enabled

	mut cfg_on := cfg_off
	cfg_on.sparse_spec_enabled = true
	mut sched_on, _, mut st_on := new_flag_test_scheduler(cfg_on)
	defer { st_on.close() }
	assert sched_on.spec_pv.enabled
}

struct BatchSpecCapture {
mut:
	decode_calls      int
	decode_lane_counts []int
	decode_max_drafts  []int
}

fn run_batch_spec_scenario(batch_spec_enabled bool, draft_mode string, gdn_staged bool) (u64, u64, int, int, int) {
	mut cfg := config.RuntimeConfig{
		page_size:             256
		chunk_size:            64
		shared_chunk_size:      64
		max_batch_size:        4
		draft_mode:            draft_mode
		draft_tokens:          3
		mtp_draft_tokens:      3
		gdn_staged:            gdn_staged
		batch_spec_enabled:    batch_spec_enabled
		gs_mmap_enabled:       false
		uniprefill_keep_ratio: 1.0
	}
	mut sched, _, mut st := new_flag_test_scheduler(cfg)
	defer { st.close() }
	mut cap := &BatchSpecCapture{}
	sched.set_forward_batch_fn(fn [mut cap] (inputs []core.ForwardVerifyInput) ![]core.ForwardVerifyOutput {
		mut all_decode := inputs.len > 0
		mut max_draft := 0
		for inp in inputs {
			if inp.is_prefill {
				all_decode = false
			}
			if inp.draft_tokens.len > max_draft {
				max_draft = inp.draft_tokens.len
			}
		}
		if all_decode {
			cap.decode_calls++
			cap.decode_lane_counts << inputs.len
			cap.decode_max_drafts << max_draft
		}
		mut outs := []core.ForwardVerifyOutput{cap: inputs.len}
		for _ in inputs {
			outs << core.ForwardVerifyOutput{
				next_token: u32(77)
			}
		}
		return outs
	})
	_ = sched.submit_request(core.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4, 5, 6, 7, 8]
		max_new_tokens: 6
	}) or { panic(err) }
	_ = sched.submit_request(core.SubmitReq{
		prompt_tokens:  [u32(11), 12, 13, 14, 15, 16, 17, 18]
		max_new_tokens: 6
	}) or { panic(err) }
	for _ in 0 .. 4 {
		snap_cfg := sched.cfg_store.snapshot()
		_ = sched.step_batch_with_cfg(&snap_cfg) or { panic(err) }
		if cap.decode_calls > 0 {
			break
		}
	}
	mut lanes := 0
	mut max_draft := 0
	if cap.decode_lane_counts.len > 0 {
		lanes = cap.decode_lane_counts[0]
	}
	if cap.decode_max_drafts.len > 0 {
		max_draft = cap.decode_max_drafts[0]
	}
	return sched.batch_spec_suppressed_steps, sched.mtp_skipped_steps, cap.decode_calls,
		lanes, max_draft
}

fn test_batch_spec_enabled_controls_suppression_and_batch_dispatch() {
	// Disabled with 2 decode lanes + dflash + staged GDN -> speculative draft suppressed.
	sup_off, skip_off, calls_off, lanes_off, draft_off := run_batch_spec_scenario(false,
		'dflash', true)
	assert sup_off >= 1
	assert skip_off >= 1
	assert calls_off >= 1
	assert lanes_off == 2
	assert draft_off == 0

	// Enabled, dflash active, gdn staged -> batch spec accepted, no suppression counters.
	sup_on, skip_on, calls_on, lanes_on, _ := run_batch_spec_scenario(true, 'dflash', true)
	assert sup_on == 0
	assert skip_on == 0
	assert calls_on >= 1
	assert lanes_on == 2

	// Enabled but GDN staging off -> capability gate falls back to suppression.
	sup_nogdn, skip_nogdn, calls_nogdn, lanes_nogdn, draft_nogdn := run_batch_spec_scenario(true,
		'dflash', false)
	assert sup_nogdn >= 1
	assert skip_nogdn >= 1
	assert calls_nogdn >= 1
	assert lanes_nogdn == 2
	assert draft_nogdn == 0

	// Enabled but non-dflash draft mode -> no dflash capability, suppression path active.
	sup_hyb, skip_hyb, calls_hyb, lanes_hyb, draft_hyb := run_batch_spec_scenario(true, 'hybrid',
		true)
	assert sup_hyb >= 1
	assert skip_hyb >= 1
	assert calls_hyb >= 1
	assert lanes_hyb == 2
	assert draft_hyb == 0
}

fn test_prefix_wait_ms_parking_duration_positive_and_zero_fallback() {
	page_size := 256
	mut cfg := config.RuntimeConfig{
		page_size:              page_size
		chunk_size:             64
		shared_chunk_size:      64
		max_batch_size:         8
		draft_mode:             'off'
		gs_mmap_enabled:        false
		uniprefill_keep_ratio:  1.0
		prefix_wait_ms:         1000
	}
	mut sched, _, mut st := new_flag_test_scheduler(cfg)
	defer { st.close() }
	sched.prefix_coalesce_min_gap = page_size
	sched.prefix_registry_cap = 8

	// Parked waiter deadline follows the configured prefix_wait_ms (1000ms here), not the
	// hardcoded 250ms fallback used only when the value is zero.
	assert sched.prefix_wait_ms == 1000
	mut shared := []u32{cap: page_size}
	for i in 0 .. page_size {
		shared << u32(100 + i)
	}
	mut prompt_a := shared.clone()
	prompt_a << [u32(41), 42]
	mut prompt_b := shared.clone()
	prompt_b << [u32(51), 52]
	t0 := time.now().unix_milli()
	_ = sched.submit_request(core.SubmitReq{
		prompt_tokens:  prompt_a
		max_new_tokens: 4
	}) or { panic(err) }
	job_b := sched.submit_request(core.SubmitReq{
		prompt_tokens:  prompt_b
		max_new_tokens: 4
	}) or { panic(err) }
	t1 := time.now().unix_milli()
	assert sched.is_job_parked_on_prefix(job_b)
	idx_b := sched.find_job_idx(job_b)
	deadline := sched.jobs[idx_b].parked_until_ms
	// 1000ms configured window, allow bounded host timing jitter and reject the 250ms fallback.
	assert deadline - t0 >= 1000
	assert deadline - t0 <= 1000 + (t1 - t0) + 50

	// Positive custom wait: 40ms window is honored exactly (bounded jitter).
	sched.prefix_wait_ms = 40
	mut other := []u32{cap: page_size}
	for i in 0 .. page_size {
		other << u32(500 + i)
	}
	mut pc := other.clone()
	pc << [u32(141), 142]
	mut pd := other.clone()
	pd << [u32(151), 152]
	t2 := time.now().unix_milli()
	_ = sched.submit_request(core.SubmitReq{
		prompt_tokens:  pc
		max_new_tokens: 4
	}) or { panic(err) }
	job_d := sched.submit_request(core.SubmitReq{
		prompt_tokens:  pd
		max_new_tokens: 4
	}) or { panic(err) }
	t3 := time.now().unix_milli()
	assert sched.is_job_parked_on_prefix(job_d)
	deadline_d := sched.jobs[sched.find_job_idx(job_d)].parked_until_ms
	assert deadline_d - t2 >= 40
	assert deadline_d - t2 <= 40 + (t3 - t2) + 50

	// Zero wait must fall back to 250ms, not park forever or expire immediately.
	sched.prefix_wait_ms = 0
	mut third := []u32{cap: page_size}
	for i in 0 .. page_size {
		third << u32(900 + i)
	}
	mut pe := third.clone()
	pe << [u32(241), 242]
	mut pf := third.clone()
	pf << [u32(251), 252]
	t4 := time.now().unix_milli()
	_ = sched.submit_request(core.SubmitReq{
		prompt_tokens:  pe
		max_new_tokens: 4
	}) or { panic(err) }
	job_f := sched.submit_request(core.SubmitReq{
		prompt_tokens:  pf
		max_new_tokens: 4
	}) or { panic(err) }
	t5 := time.now().unix_milli()
	assert sched.is_job_parked_on_prefix(job_f)
	deadline_f := sched.jobs[sched.find_job_idx(job_f)].parked_until_ms
	assert deadline_f - t4 >= 250
	assert deadline_f - t4 <= 250 + (t5 - t4) + 50

	// Lookup-session TTL semantics differ: 0 -> 300s default, positive -> exact ms.
	st_zero := template.new_session_pattern_store(0, 8, 4, 16)
	assert st_zero.ttl_ms == 300_000
	st_pos := template.new_session_pattern_store(15, 8, 4, 16)
	assert st_pos.ttl_ms == 15
}
