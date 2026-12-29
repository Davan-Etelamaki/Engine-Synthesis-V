// Scope: Deterministic CPU proofs for bounded single-flight prefix dedup and hetero SampleParams[].
// Targets: Scheduler prefix wait registry, try_attach_cached_prefix_to_waiter, and SampleParams helpers.
// Invariants: waiter parks until leader finishes then gets a real radix prefix hit; abort/timeout
// unparks cleanly without losing tokens; registry never exceeds cap; hetero batches preserve per-lane params.
module core

import config
import draft.store
import draft.template
import kv.core as kv_core
import math

fn test_single_flight_prefix_hit_abort_timeout_and_cap() {
	page_size := 4
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:             page_size
		chunk_size:            64
		max_batch_size:        8
		draft_mode:            'off'
		gs_mmap_enabled:       false
		uniprefill_keep_ratio: 1.0
	})
	mut ms := store.new_mmap_store('', 64)
	mut pt := kv_core.new_page_table(64, page_size, false, false)
	mut sched := new_scheduler(cs, unsafe { &ms }, &pt)
	assert effective_prefix_wait_ms(0) == 250
	assert effective_prefix_wait_ms(7) == 7
	assert effective_prefix_wait_ms(250) == 250
	// new_scheduler must canonicalize cfg.prefix_wait_ms (default 0 -> 250 ms).
	assert sched.prefix_wait_ms == 250
	// Lookup-session TTL is a separate contract: it must remain the draft store's
	// 300,000 ms default, never the prefix-coalesce parking wait.
	assert template.new_session_pattern_store(0, 64, 12, 8192).ttl_ms == 300_000
	assert template.lookup_session_default_ttl_ms == 300_000
	assert sched.spec_ctrl.session_patterns.ttl_ms == template.lookup_session_default_ttl_ms
	mut cs_explicit := config.new_config_store(config.RuntimeConfig{
		page_size:      page_size
		chunk_size:     64
		max_batch_size: 8
		draft_mode:     'off'
		prefix_wait_ms: 5000
	})
	mut sched_explicit := new_scheduler(cs_explicit, unsafe { &ms }, &pt)
	assert sched_explicit.prefix_wait_ms == 5000
	assert sched_explicit.spec_ctrl.session_patterns.ttl_ms == template.lookup_session_default_ttl_ms
	sched.prefix_coalesce_min_gap = page_size
	sched.prefix_wait_ms = 500
	sched.prefix_registry_cap = 4

	shared_prefix := [u32(10), 11, 12, 13, 20, 21, 22, 23, 30, 31, 32, 33]
	mut prompt_a := shared_prefix.clone()
	prompt_a << [u32(41), 42]
	mut prompt_b := shared_prefix.clone()
	prompt_b << [u32(51), 52]

	// 1. Leader A registers in-flight prefix; waiter B parks and skips duplicate prefill.
	job_a := sched.submit_request(SubmitReq{
		prompt_tokens:  prompt_a
		max_new_tokens: 4
	}) or { panic(err) }
	job_b := sched.submit_request(SubmitReq{
		prompt_tokens:  prompt_b
		max_new_tokens: 4
	}) or { panic(err) }
	assert sched.active_in_flight_prefixes() == 1
	assert sched.is_job_parked_on_prefix(job_b)
	assert sched.prefix_coalesce_parks == 1

	pre_ids, _ := sched.next_prefill_batch()
	assert job_a in pre_ids
	assert job_b !in pre_ids

	// 2. Leader A completes prefill -> waiter B unparks WITH a real Radix prefix hit.
	snap_cfg := sched.cfg_store.snapshot()
	_ = sched.step_batch_with_cfg(&snap_cfg) or { panic(err) }
	assert !sched.is_job_parked_on_prefix(job_b)
	assert sched.active_in_flight_prefixes() == 0
	assert sched.prefix_coalesce_hits == 1
	idx_b := sched.find_job_idx(job_b)
	assert idx_b >= 0
	assert sched.jobs[idx_b].seq_len == shared_prefix.len
	assert sched.jobs[idx_b].prompt_left == 2
	assert sched.jobs[idx_b].page_ids.len == shared_prefix.len / 4

	// 3. Leader C aborts (cancel) -> waiter D unparks cleanly and falls back to full prefill.
	prefix_c := [u32(101), 102, 103, 104, 105, 106, 107, 108, 109]
	mut prompt_d := prefix_c[..8].clone()
	prompt_d << [u32(201), 202]
	job_c := sched.submit_request(SubmitReq{
		prompt_tokens:  prefix_c
		max_new_tokens: 4
	}) or { panic(err) }
	job_d := sched.submit_request(SubmitReq{
		prompt_tokens:  prompt_d
		max_new_tokens: 4
	}) or { panic(err) }
	assert sched.is_job_parked_on_prefix(job_d)
	assert sched.cancel_request(job_c)
	assert !sched.is_job_parked_on_prefix(job_d)
	assert sched.prefix_coalesce_fallbacks == 1
	idx_d := sched.find_job_idx(job_d)
	assert idx_d >= 0 && sched.jobs[idx_d].prompt_left == prompt_d.len

	// 4. Timeout fallback: waiter F unparks cleanly when parked_until_ms has expired.
	prefix_e := [u32(301), 302, 303, 304, 305, 306, 307, 308, 309]
	mut prompt_f := prefix_e[..8].clone()
	prompt_f << [u32(401), 402]
	_ = sched.submit_request(SubmitReq{
		prompt_tokens:  prefix_e
		max_new_tokens: 4
	}) or { panic(err) }
	job_f := sched.submit_request(SubmitReq{
		prompt_tokens:  prompt_f
		max_new_tokens: 4
	}) or { panic(err) }
	assert sched.is_job_parked_on_prefix(job_f)
	idx_f := sched.find_job_idx(job_f)
	sched.jobs[idx_f].parked_until_ms = 1
	_, _ = sched.next_prefill_batch()
	assert !sched.is_job_parked_on_prefix(job_f)
	assert sched.prefix_coalesce_fallbacks == 2
	assert sched.jobs[sched.find_job_idx(job_f)].prompt_left == prompt_f.len

	// 5. Registry cap bound: registering more unique prefixes than cap never exceeds prefix_registry_cap.
	sched.prefix_registry_cap = 2
	for k := 0; k < 6; k++ {
		_ = sched.register_in_flight_prefix(sched.jobs[0].id + 100 + k, u64(0), u64(9000 + k), 8,
			1_000_000)
	}
	assert sched.active_in_flight_prefixes() <= sched.prefix_registry_cap
	// Live prefilling cap test: create 3 unique active leaders with cap=2.
	mut live_ids := []int{}
	for k := 0; k < 3; k++ {
		base := u32(1000 + k * 50)
		live_ids << sched.submit_request(SubmitReq{
			prompt_tokens:  [base, base + 1, base + 2, base + 3, base + 4, base + 5, base + 6,
				base + 7, base + 8]
			max_new_tokens: 4
		}) or { panic(err) }
	}
	assert sched.active_in_flight_prefixes() <= sched.prefix_registry_cap
	for lid in live_ids {
		_ = sched.cancel_request(lid)
	}
}

fn test_heterogeneous_batch_sample_params() {
	page_size := 4
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:             page_size
		chunk_size:            64
		max_batch_size:        8
		draft_mode:            'off'
		gs_mmap_enabled:       false
		uniprefill_keep_ratio: 1.0
	})
	mut ms := store.new_mmap_store('', 64)
	mut pt := kv_core.new_page_table(64, page_size, false, false)
	mut sched := new_scheduler(cs, unsafe { &ms }, &pt)

	// Submit 3 concurrent lanes with distinct sampling descriptors.
	j1 := sched.submit_request(SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 4
		temperature:    0.0
		top_k:          1
		seed:           11
	}) or { panic(err) }
	j2 := sched.submit_request(SubmitReq{
		prompt_tokens:  [u32(5), 6, 7, 8]
		max_new_tokens: 4
		temperature:    0.7
		top_p:          0.9
		top_k:          40
		min_p:          0.05
		seed:           42
	}) or { panic(err) }
	j3 := sched.submit_request(SubmitReq{
		prompt_tokens:  [u32(9), 10, 11, 12]
		max_new_tokens: 4
		temperature:    0.4
		rep_penalty:    1.15
		freq_penalty:   0.2
		pres_penalty:   0.1
		seed:           99
	}) or { panic(err) }

	// Helper extraction & hetero detection.
	sps, hetero := sched.batch_sample_params_for_jobs([j1, j2, j3])
	assert hetero
	assert sps.len == 3
	assert sps[0].is_greedy() && sps[0].seed == 11
	assert !sps[1].is_greedy() && sps[1].top_k == 40 && sps[1].top_p == f32(0.9)
		&& sps[1].min_p == f32(0.05) && sps[1].seed == 42
	assert !sps[2].is_greedy() && sps[2].rep_penalty == f32(1.15)
		&& sps[2].freq_penalty == f32(0.2) && sps[2].pres_penalty == f32(0.1)
		&& sps[2].seed == 99

	// Out-of-range fallback.
	assert resolve_lane_sample_params(sps, 99).is_greedy()
	assert resolve_lane_sample_params(sps, 1).seed == 42

	// Homogeneous check & direct normalized / eql_sampler coverage.
	raw_sp := SampleParams{ temperature: -1.0, top_p: 2.0, top_k: -3, min_p: 5.0, rep_penalty: 0.0 }
	norm_sp := raw_sp.normalized()
	assert norm_sp.eql_sampler(SampleParams{})
	assert !sps[0].eql_sampler(sps[1])
	same_inps := [
		ForwardVerifyInput{ job_id: j1, sample_params: sps[0] },
		ForwardVerifyInput{ job_id: j2, sample_params: sps[0] },
	]
	_, same_hetero := build_batch_sample_params(same_inps)
	assert !same_hetero

	// End-to-end batched decode step preserves per-lane SampleParams in forward_batch_fn.
	mut cap_box := &CapturedBatchSamplers{}
	sched.set_forward_batch_fn(fn [mut cap_box] (inputs []ForwardVerifyInput) ![]ForwardVerifyOutput {
		cap_box.items.clear()
		mut outs := []ForwardVerifyOutput{cap: inputs.len}
		for inp in inputs {
			cap_box.items << inp.sample_params
			outs << ForwardVerifyOutput{
				next_token: u32(77)
			}
		}
		return outs
	})
	// Advance prefills so all 3 jobs enter decode, then run 1 batched decode step.
	for _ in 0 .. 4 {
		snap_cfg := sched.cfg_store.snapshot()
	_ = sched.step_batch_with_cfg(&snap_cfg) or { panic(err) }
		if sched.last_batch_sample_params.len == 3 {
			break
		}
	}
	assert sched.last_batch_hetero
	assert sched.last_batch_sample_params.len == 3
	assert cap_box.items.len == 3
	assert cap_box.items[0].is_greedy()
	assert cap_box.items[1].top_k == 40 && cap_box.items[1].seed == 42
	assert cap_box.items[2].rep_penalty == f32(1.15) && cap_box.items[2].seed == 99
}

struct CapturedBatchSamplers {
mut:
	items []SampleParams
}

struct WaiterRollbackCounters {
mut:
	ms_calls    int
	pg_calls    int
	fail_ms     bool
	fail_pg     bool
}

fn test_waiter_prefix_attach_transactional_rollback() {
	page_size := 4
	shared_prefix := [u32(10), 11, 12, 13, 20, 21, 22, 23]
	mut prompt_a := shared_prefix.clone()
	prompt_a << [u32(31), 32]
	mut prompt_b := shared_prefix.clone()
	prompt_b << [u32(41), 42]

	// Case 1: on_restore_milestone fails after attach_prefix_pages -> pages rolled back.
	// Case 2: on_restore_prefix_pages fails after milestone restore -> pages rolled back.
	for mode in [0, 1] {
		mut cs := config.new_config_store(config.RuntimeConfig{
			page_size:             page_size
			chunk_size:            64
			max_batch_size:        4
			draft_mode:            'off'
			gs_mmap_enabled:       false
			uniprefill_keep_ratio: 1.0
		})
		mut ms := store.new_mmap_store('', 64)
		mut pt := kv_core.new_page_table(32, page_size, false, false)
		mut sched := new_scheduler(cs, unsafe { &ms }, &pt)
		sched.prefix_coalesce_min_gap = page_size
		sched.prefix_wait_ms = 500
		sched.prefix_registry_cap = 4

		mut c := &WaiterRollbackCounters{
			fail_ms: mode == 0
			fail_pg: mode == 1
		}
		sched.set_milestone_hooks(
			fn (slot int, gdn_dst voidptr, ple_dst voidptr) !([]i64, int) {
				return [i64(slot)], 1
			},
			fn [mut c] (slot int, gdn_src voidptr, ple_src voidptr, hist []i64, photon_len int) ! {
				_ = slot
				_ = gdn_src
				_ = ple_src
				_ = hist
				_ = photon_len
				c.ms_calls++
				if c.fail_ms {
					return error('injected waiter milestone fault')
				}
			},
			4,
			16,
			16,
		)
		sched.set_prefix_page_hooks(
			fn (slot int, page_ids []int, page_size int) ! {},
			fn [mut c] (slot int, page_ids []int, page_size int) ! {
				_ = slot
				_ = page_ids
				_ = page_size
				c.pg_calls++
				if c.fail_pg {
					return error('injected waiter prefix page fault')
				}
			},
		)

		base_pages := pt.free_list.len
		job_a := sched.submit_request(SubmitReq{
			prompt_tokens:  prompt_a
			max_new_tokens: 4
		}) or { panic(err) }
		job_b := sched.submit_request(SubmitReq{
			prompt_tokens:  prompt_b
			max_new_tokens: 4
		}) or { panic(err) }
		assert sched.is_job_parked_on_prefix(job_b)

		// Step 1 snapshots the milestone at the page boundary; step 2 finishes prefill
		// and triggers waiter attach rollback.
		for _ in 0 .. 2 {
			snap_cfg := sched.cfg_store.snapshot()
	_ = sched.step_batch_with_cfg(&snap_cfg) or { panic(err) }
			if !sched.is_job_parked_on_prefix(job_b) {
				break
			}
		}
		assert !sched.is_job_parked_on_prefix(job_b)
		assert c.ms_calls == 1
		if mode == 0 {
			assert c.pg_calls == 0
		} else {
			assert c.pg_calls == 1
		}
		assert sched.prefix_coalesce_hits == 0
		assert sched.prefix_coalesce_fallbacks == 1

		idx_b := sched.find_job_idx(job_b)
		assert idx_b >= 0
		assert sched.jobs[idx_b].seq_len == 0
		assert sched.jobs[idx_b].prefix_synced_len == 0
		assert sched.jobs[idx_b].page_ids.len == 0
		assert job_b !in pt.seq_pages

		assert sched.cancel_request(job_a)
		assert sched.cancel_request(job_b)
		sched.reset_radix_cache()
		assert pt.free_list.len == base_pages, 'waiter rollback leaked pages (mode=${mode}): ${pt.free_list.len}/${base_pages}'
	}
}

fn test_sample_params_sanitizes_nan_and_inf() {
	nan := f32(math.nan())
	pos_inf := f32(math.inf(1))
	neg_inf := f32(math.inf(-1))

	n_nan := SampleParams{
		temperature:  nan
		top_p:        nan
		min_p:        nan
		rep_penalty:  nan
		freq_penalty: nan
		pres_penalty: nan
	}.normalized()
	assert n_nan.temperature == 0.0
	assert n_nan.top_p == 1.0
	assert n_nan.min_p == 0.0
	assert n_nan.rep_penalty == 1.0
	assert n_nan.freq_penalty == 0.0
	assert n_nan.pres_penalty == 0.0

	n_pinf := SampleParams{
		temperature:  pos_inf
		top_p:        pos_inf
		min_p:        pos_inf
		rep_penalty:  pos_inf
		freq_penalty: pos_inf
		pres_penalty: pos_inf
	}.normalized()
	assert n_pinf.temperature == 0.0
	assert n_pinf.top_p == 1.0
	assert n_pinf.min_p == 0.0
	assert n_pinf.rep_penalty == 1.0
	assert n_pinf.freq_penalty == 0.0
	assert n_pinf.pres_penalty == 0.0

	n_ninf := SampleParams{
		temperature:  neg_inf
		rep_penalty:  neg_inf
		freq_penalty: neg_inf
		pres_penalty: neg_inf
	}.normalized()
	assert n_ninf.temperature == 0.0
	assert n_ninf.rep_penalty == 1.0
	assert n_ninf.freq_penalty == 0.0
	assert n_ninf.pres_penalty == 0.0

	n_ok := SampleParams{
		temperature:  0.6
		top_p:        0.9
		min_p:        0.05
		rep_penalty:  1.1
		freq_penalty: 0.2
		pres_penalty: -0.1
	}.normalized()
	assert n_ok.temperature == f32(0.6)
	assert n_ok.rep_penalty == f32(1.1)
	assert n_ok.freq_penalty == f32(0.2)
	assert n_ok.pres_penalty == f32(-0.1)
}

fn test_host_stage_hooks_registration_and_fail_closed() {
	page_size := 4
	mut cs := config.new_config_store(config.RuntimeConfig{
		page_size:      page_size
		chunk_size:     64
		max_batch_size: 8
		draft_mode:     'off'
	})
	mut ms := store.new_mmap_store('', 64)
	mut pt := kv_core.new_page_table(64, page_size, false, false)
	mut sched := new_scheduler(cs, unsafe { &ms }, &pt)
	assert sched.on_kv_host_stage_prepare == none
	assert sched.on_kv_host_stage_finish == none
	sched.set_kv_host_stage_hooks(stage_prepare_stub, stage_finish_stub)
	assert sched.on_kv_host_stage_prepare != none
	assert sched.on_kv_host_stage_finish != none
	// Missing host page must fail closed through the fallback restore path rather
	// than reporting success without moving any bytes.
	mut restore_failed := false
	_ = sched.restore_host_kv_page(u64(0xdeadbeef), false) or {
		restore_failed = true
		0
	}
	assert restore_failed
}

fn stage_prepare_stub() !HostKvStage {
	return error('unused test hook')
}

fn stage_finish_stub(pid int, nbytes u64) ! {
	_ = pid
	_ = nbytes
	return error('unused test hook')
}
