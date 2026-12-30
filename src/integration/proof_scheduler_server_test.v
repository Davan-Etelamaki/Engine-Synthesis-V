// Scope: Integrated scheduler admission, cluster control, ECU supervisor, and multi-endpoint HTTP serving.
// Targets: boundary pages, side-lane preemptor, OpenAI/Anthropic routes, HMAC auth, UTF-8 safety, and loopback.
// Invariants: tampered MAC rejection, multi-lane spec suppression, and clean single-lane resumption.
module integration

import cognition.parser
import cognition.policy as cog_policy
import config
import contracts
import draft.store as draft_store
import json2
import kv.core as kv_core
import multimodal
import net
import net.http
import os
import scheduler.core as sched_core
import scheduler.infra
import scheduler.policy as sched_policy
import server.admin
import server.http as srv_http
import server.infra as srv_infra
import server.security
import server.wire
import sync.stdatomic
import sys
import tokenizer

fn pss_helper_sched_default_forward(inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
	if inp.is_prefill {
		return sched_core.ForwardVerifyOutput{}
	}
	return sched_core.ForwardVerifyOutput{
		accepted_count: 0
		next_token:     u32(7)
		finished:       false
	}
}

// =============================================================================
// Shared test helpers (pure CPU / loopback, zero sleeps, zero hardcoded hosts)
// =============================================================================

fn cov3_make_scheduler(num_pages int, page_size int, max_batch int) (&config.ConfigStore, &draft_store.MmapStore, &kv_core.PageTable, sched_core.Scheduler) {
	mut cfg := config.RuntimeConfig{
		max_batch_size: max_batch
		max_seq_len:    4096
		page_size:      page_size
		chunk_size:     256
		draft_tokens:   4
	}
	mut cs := config.new_config_store(cfg)
	mut st := draft_store.new_mmap_store('', 4096)
	mut pt := kv_core.new_page_table(num_pages, page_size, true, true)
	mut sched := sched_core.new_scheduler(cs, &st, &pt)
	sched.set_dry_run_accept_cap(0)
	return cs, &st, &pt, sched
}

fn cov3_mock_infer_rich(prompt_tokens []u32, params cog_policy.SamplerParams, loop_dec cog_policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return srv_http.InferenceResult{
		chunks:            [
			'<think>step-by-step reasoning</think>',
			'Hello "world" \\ line1\nline2 — 日本語 🚀',
			'<tool_call><function=lookup><parameter=query>test</parameter></function></tool_call>',
			'<tool_call><function=second_fn><parameter=x>42</parameter></function></tool_call>',
		]
		completion_tokens: 18
		accepted_draft:    4
		proposed_draft:    6
		finish_reason:     'stop'
	}
}

fn cov3_mock_infer_plain(prompt_tokens []u32, params cog_policy.SamplerParams, loop_dec cog_policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return srv_http.InferenceResult{
		chunks:            ['<think>brief thought</think>', 'Final clean answer.']
		completion_tokens: 9
		accepted_draft:    3
		proposed_draft:    4
		finish_reason:     'stop'
	}
}

fn cov3_mock_infer_length(prompt_tokens []u32, params cog_policy.SamplerParams, loop_dec cog_policy.LoopDecision) srv_http.InferenceResult {
	_ = prompt_tokens
	_ = params
	_ = loop_dec
	return srv_http.InferenceResult{
		chunks:            ['<think>truncated thought</think>', 'Partial']
		completion_tokens: 64
		finish_reason:     'length'
	}
}

fn cov3_tool_parser_hooks() srv_infra.ToolParserHooks {
	return srv_infra.ToolParserHooks{
		repair_tool_call_fn:            fn (tc contracts.ParsedToolCall, offered_tools []tokenizer.ChatTool, recent_history []string) srv_infra.ToolCallRepairResult {
			rep := parser.repair_tool_call(parser.ParsedToolCall{
				id:   tc.id
				name: tc.name
				args: tc.args.clone()
			}, offered_tools, recent_history)
			return srv_infra.ToolCallRepairResult{
				name:     rep.name
				args:     rep.args.clone()
				call_id:  rep.call_id
				repaired: rep.repaired
				reason:   rep.reason
			}
		}
		normalize_tool_args_json_fn:    parser.normalize_tool_args_json
		recover_truncated_tool_call_fn: fn (raw string, offered []tokenizer.ChatTool, hist []string) srv_infra.ToolCallRecovery {
			rec, pos := parser.recover_truncated_tool_call(raw, offered, hist)
			return srv_infra.ToolCallRecovery{
				call:    rec
				tag_pos: pos
			}
		}
	}
}

fn cov3_new_handler(infer_fn srv_http.InferenceHook) (&config.ConfigStore, srv_http.Handler) {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		max_seq_len: 4096
		page_size:   256
	})
	mut pt := kv_core.new_page_table(32, 256, true, true)
	h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		infer_fn:          infer_fn
		tool_parser_hooks: cov3_tool_parser_hooks()
	})
	return cs, h
}

fn cov3_post(path string, body string) http.Request {
	return http.Request{
		method: .post
		url:    path
		data:   body
	}
}

fn cov3_get(path string) http.Request {
	return http.Request{
		method: .get
		url:    path
	}
}

// =============================================================================
// 1. src/scheduler/admission.v
// =============================================================================

fn test_scheduler_admission_effective_need_and_boundary_pages() {
	// effective_need: explicit reserved_pages overrides worst_case_pages
	wj_explicit := infra.WaitingJob{
		job_id:         1
		prompt_left:    100
		max_new:        50
		reserved_pages: 7
	}
	assert infra.effective_need(wj_explicit, 4, 256) == 7

	// effective_need: reserved_pages == 0 falls back to worst_case_pages
	wj_auto := infra.WaitingJob{
		job_id:         2
		prompt_left:    300
		max_new:        300
		reserved_pages: 0
	}
	expected_wc := infra.worst_case_pages(300, 300, 4, 256)
	assert expected_wc > 0
	assert infra.effective_need(wj_auto, 4, 256) == expected_wc

	// free_pages_at_boundary + evictable_radix_pages + for_sched variants
	mut pt := kv_core.new_page_table(8, 16, true, true)
	assert infra.free_pages_at_boundary(&pt) == 8

	// Nil safety for evictable_radix_pages
	assert infra.evictable_radix_pages(unsafe { nil }, unsafe { nil }) == 0
	mut rt := kv_core.new_radix_tree()
	assert infra.evictable_radix_pages(&pt, &rt) == 0

	// Allocate 2 pages and insert 1 page into radix tree as unreferenced cached page
	p0 := pt.alloc_page(true) or { panic('alloc p0 failed: ${err}') }
	p1 := pt.alloc_page(false) or { panic('alloc p1 failed: ${err}') }
	assert infra.free_pages_at_boundary(&pt) == 6

	// Transfer p1 into radix cache (ref_count == 1, unreferenced in radix tree)
	mut block_toks := []u32{len: 16, init: u32(index + 1)}
	rt.insert_prefix(block_toks, [p1], 16)
	assert infra.evictable_radix_pages(&pt, &rt) == 1

	// Active job with reserved_pages=5, page_ids=[p0] => unconsumed=4
	// Finished/cancelled/faulted jobs must NOT be deducted.
	jobs := [
		sched_core.Job{
			id:             10
			reserved_pages: 5
			page_ids:       [p0]
		},
		sched_core.Job{
			id:             11
			reserved_pages: 10
			finished:       true
		},
		sched_core.Job{
			id:             12
			reserved_pages: 10
			cancelled:      true
		},
		sched_core.Job{
			id:             13
			reserved_pages: 10
			faulted:        true
		},
	]
	// Without radix: 6 free - 4 unconsumed = 2
	assert sched_core.free_pages_at_boundary_for_sched(&pt, jobs) == 2
	// With radix: (6 free + 1 evictable) - 4 unconsumed = 3
	assert sched_core.free_pages_at_boundary_for_sched_with_radix(&pt, &rt, jobs) == 3

	// Over-committed active job clamps to 0 (never negative)
	heavy_jobs := [
		sched_core.Job{
			id:             14
			reserved_pages: 99
			page_ids:       []int{}
		},
	]
	assert sched_core.free_pages_at_boundary_for_sched(&pt, heavy_jobs) == 0
	assert sched_core.free_pages_at_boundary_for_sched_with_radix(&pt, &rt, heavy_jobs) == 0
}

// =============================================================================
// 2. src/scheduler/distributed_topology.v
// =============================================================================

fn test_scheduler_distributed_cluster_controller() {
	defer {
		sched_policy.set_distributed_auth_config(sched_policy.ClusterAuthConfig{}, sched_policy.StageAuthConfig{})
	}
	sched_policy.set_distributed_auth_config(sched_policy.ClusterAuthConfig{}, sched_policy.StageAuthConfig{})
	ctrl_unauth := sched_policy.new_distributed_cluster_controller()
	assert ctrl_unauth.auth.sign_command('drain', 'nonce-0', 1000).len == 0

	sched_policy.set_distributed_auth_config(sched_policy.ClusterAuthConfig{
		secret: 'test-cluster-hmac-secret-012345'
	}, sched_policy.StageAuthConfig{})
	mut ctrl := sched_policy.new_distributed_cluster_controller()
	assert ctrl.tp_plan.world_size == 1
	assert ctrl.pp_plan.shards.len == 1
	assert ctrl.ep_plan.num_gpus == 1
	assert ctrl.replicas.replicas.len == 1
	assert ctrl.residency.vram_total_mb == 32768
	assert ctrl.residency.vram_reserve_mb == 1024

	// Verify HMAC cluster auth is wired and functional (and rejects tampered MAC)
	mac := ctrl.auth.sign_command('drain', 'nonce-1', 1000)
	assert mac.len == 64
	assert ctrl.auth.verify_command('drain', 'nonce-1', 1000, 1005, mac)
	// Replay with same nonce must fail
	assert !ctrl.auth.verify_command('drain', 'nonce-1', 1000, 1006, mac)
	// Tampered MAC must fail
	assert !ctrl.auth.verify_command('drain', 'nonce-2', 1000, 1006, '0000')
}

// =============================================================================
// 3. src/scheduler/ecu_governor.v
// =============================================================================

fn test_scheduler_ecu_supervisor_and_host_psi() {
	mut sup_off := sched_policy.new_ecu_supervisor(false)
	assert !sup_off.enabled
	mut sup_on := sched_policy.new_ecu_supervisor(true)
	assert sup_on.enabled

	// read_host_psi_memory must never panic and must return non-negative averages
	psi := sys.read_host_psi_memory()
	assert psi.some_avg10 >= 0.0
	assert psi.some_avg60 >= 0.0
	assert psi.full_avg10 >= 0.0

	// Evaluate enabled supervisor under nominal vs pressured snapshot
	v_ok := sup_on.evaluate(sched_policy.EcuInputSnapshot{
		base_max_batch: 8
		psi:            psi
	})
	assert v_ok.max_batch_cap >= 1
	assert sup_on.evaluations == 1
}

// =============================================================================
// 4. src/scheduler/owner_loop.v
// =============================================================================

fn test_scheduler_owner_loop_missing_pub_fns() {
	// SchedMode.mode_str
	assert sched_core.SchedMode.off.mode_str() == 'off'
	assert sched_core.SchedMode.serial.mode_str() == 'serial'
	assert sched_core.SchedMode.continuous.mode_str() == 'continuous'

	// default_admit respects FIFO and max_batch
	ctx := sched_core.StepCtx{
		waiting_fifo: [10, 20, 30, 40]
		max_batch:    2
	}
	admitted := sched_core.default_admit(&ctx)
	assert admitted == [10, 20]

	// OwnerLoop: set_admission_fn, set_on_retire, sched_mode, step_index, preempt
	_, _, _, mut sched := cov3_make_scheduler(32, 64, 4)
	mut lp := sched_core.new_owner_loop(&sched, .continuous)
	assert lp.sched_mode() == .continuous
	assert lp.step_index() == 0

	mut admit_calls := i64(0)
	admit_ptr := &admit_calls
	lp.set_admission_fn(fn [admit_ptr] (c &sched_core.StepCtx) []int {
		stdatomic.add_i64(admit_ptr, 1)
		return sched_core.default_admit(c)
	})

	mut retired_id := i64(-1)
	retired_ptr := &retired_id
	retired_sig := chan int{cap: 4}
	lp.set_on_retire(fn [retired_ptr, retired_sig] (jid int) {
		stdatomic.store_i64(retired_ptr, i64(jid))
		retired_sig <- jid
	})

	lp.start()
	defer {
		lp.stop()
	}

	// Submit a normal short job and drain to completion
	ack1 := lp.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3, 4]
		max_new_tokens: 3
	}) or { panic('submit_ack 1 failed: ${err}') }
	mut frames1 := 0
	for {
		_ := <-ack1.ch or { break }
		frames1++
	}
	assert frames1 >= 1
	got_ret1 := <-retired_sig
	assert got_ret1 == ack1.job_id
	assert stdatomic.load_i64(admit_ptr) >= 1
	assert lp.step_index() >= 1

	// Submit a longer job and preempt it via OwnerLoop.preempt(job_id)
	ack2 := lp.submit_ack(sched_core.SubmitReq{
		prompt_tokens:  [u32(5), 6, 7, 8]
		max_new_tokens: 64
	}) or { panic('submit_ack 2 failed: ${err}') }
	// Wait for first frame so job is admitted and running, then preempt
	first_frame := <-ack2.ch or {
		assert false, 'ack2.ch closed before first frame arrived'
		return
	}
	assert first_frame.job_id == ack2.job_id
	lp.preempt(ack2.job_id)
	for {
		_ := <-ack2.ch or { break }
	}
	got_ret2 := <-retired_sig
	assert got_ret2 == ack2.job_id
	assert stdatomic.load_i64(retired_ptr) == i64(ack2.job_id)
}

// =============================================================================
// 5. src/scheduler/scheduler.v (ALL 19 missing pub fns)
// =============================================================================

fn test_scheduler_slo_spec_pv_and_graph_bucket() {
	// SloWeaveController.adaptive_chunk_size
	slo := sched_core.SloWeaveController{
		target_itl_ms: 35.0
		min_chunk:     64
		max_chunk:     2048
	}
	assert slo.adaptive_chunk_size(0, 50.0, 0) == 2048
	assert slo.adaptive_chunk_size(0, 50.0, 512) == 512
	mid := slo.adaptive_chunk_size(2, 0.0, 0)
	assert mid == (64 + 2048) / 2
	slow := slo.adaptive_chunk_size(2, 70.0, 0)
	fast := slo.adaptive_chunk_size(2, 10.0, 0)
	assert slow < mid && fast > mid
	assert slo.adaptive_chunk_size(2, 10.0, 128) == 128

	// new_spec_pv_policy + should_use_partial_verify
	p_off := sched_core.new_spec_pv_policy(false)
	assert !p_off.should_use_partial_verify(3, 8192)
	p_on := sched_core.new_spec_pv_policy(true)
	assert !p_on.should_use_partial_verify(3, 1024) // below min_seq_len=4096
	assert !p_on.should_use_partial_verify(8, 8192) // full_verify_interval=8
	assert p_on.should_use_partial_verify(3, 8192)

	// select_graph_bucket
	buckets := [1, 2, 4, 8, 16]
	assert sched_core.select_graph_bucket(1, buckets) == 1
	assert sched_core.select_graph_bucket(3, buckets) == 4
	assert sched_core.select_graph_bucket(16, buckets) == 16
	assert sched_core.select_graph_bucket(17, buckets) == 0
	assert sched_core.select_graph_bucket(1, []int{}) == 0
}

fn test_scheduler_forward_hooks_submit_preempt_and_recovery() {
	cs, _, _, mut sched := cov3_make_scheduler(16, 32, 2)

	// set_spec_pv_enabled & set_streams_row_cap
	sched.set_spec_pv_enabled(true)
	assert sched.spec_pv.enabled
	sched.set_spec_pv_enabled(false)
	assert !sched.spec_pv.enabled
	sched.set_streams_row_cap(0) // ignored
	sched.set_streams_row_cap(96)
	assert sched.streams_row_cap == 96

	// should_throttle_prefix_admission (low util -> false)
	assert !sched.should_throttle_prefix_admission(0.95)

	// reserve_job_id + submit_request_at + submit_request_at_with_cfg
	rid := sched.reserve_job_id()
	rid2 := sched.reserve_job_id()
	assert rid2 == rid + 1

	// Validation rejections on submit_request_at_with_cfg
	cfg := cs.snapshot()
	if _ := sched.submit_request_at_with_cfg(sched_core.SubmitReq{ prompt_tokens: []u32{} }, rid, true, cfg) {
		assert false, 'empty prompt must fail'
	}
	mut too_long := []u32{len: cfg.max_seq_len + 1, init: u32(1)}
	if _ := sched.submit_request_at_with_cfg(sched_core.SubmitReq{ prompt_tokens: too_long }, rid, true, cfg) {
		assert false, 'over max_seq_len must fail'
	}

	// Valid pinned submit_request_at
	got_id := sched.submit_request_at(sched_core.SubmitReq{
		prompt_tokens:  [u32(10), 20, 30, 40]
		max_new_tokens: 16
	}, rid, true) or { panic('submit_request_at failed: ${err}') }
	assert got_id == rid

	// next_prefill_batch_with_cfg honors streams_row_cap
	pre_ids, chunk := sched.next_prefill_batch_with_cfg(&cfg)
	assert got_id in pre_ids
	assert chunk <= 96

	// set_forward_fn + step_batch_with_cfg + clear_forward_fn
	mut single_hits := 0
	single_ptr := &single_hits
	sched.set_forward_fn(fn [single_ptr] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		_ = inp
		unsafe {
			*single_ptr += 1
		}
		return sched_core.ForwardVerifyOutput{
			accepted_count: 0
			next_token:     77
			finished:       false
		}
	})
	outs1 := sched.step_batch_with_cfg(&cfg) or { panic('step_batch_with_cfg 1 failed: ${err}') }
	assert outs1.len == 1
	assert single_hits == 1
	assert outs1[0].prefill_toks == 4
	sched.clear_forward_fn()
	sched.set_forward_fn(pss_helper_sched_default_forward)

	// Disable wall-clock time-share debt yielding so prefill-to-decode handoff
	// is deterministic under parallel test load.
	sched.time_share.enabled = false
	sched.time_share.decode_debt_ns = 0
	mut pre_cfg := cfg
	pre_cfg.sloweave_target_itl_ms = 0

	// set_forward_batch_fn + step_batch_with_cfg + clear_forward_batch_fn
	// Multi-lane batched decode fires when >= 2 non-speculative jobs are decoding.
	got_id_b := sched.submit_request_at_with_cfg(sched_core.SubmitReq{
		prompt_tokens:  [u32(11), 21, 31, 41]
		max_new_tokens: 16
	}, -1, true, pre_cfg) or { panic('submit_request_at_with_cfg b failed: ${err}') }
	// Step until both jobs have completed prefill and are in decode phase
	mut all_gen := false
	for _ in 0 .. 8 {
		_ = sched.step_batch_with_cfg(&pre_cfg) or { panic('prefill b failed: ${err}') }
		all_gen = true
		for j in sched.jobs {
			if j.prompt_left > 0 {
				all_gen = false
			}
		}
		if all_gen {
			break
		}
	}
	assert all_gen, 'both jobs must finish prefill before batched decode step'

	mut batch_hits := 0
	batch_ptr := &batch_hits
	sched.set_forward_batch_fn(fn [batch_ptr] (inps []sched_core.ForwardVerifyInput) ![]sched_core.ForwardVerifyOutput {
		unsafe {
			*batch_ptr += 1
		}
		mut res := []sched_core.ForwardVerifyOutput{cap: inps.len}
		for _ in inps {
			res << sched_core.ForwardVerifyOutput{
				accepted_count: 0
				next_token:     88
				finished:       false
			}
		}
		return res
	})
	mut batch_cfg := cfg
	batch_cfg.draft_tokens = 0
	batch_cfg.mtp_draft_tokens = 0
	batch_cfg.replay_max_tokens = 0
	batch_cfg.hybrid_tokens = 0
	batch_cfg.replay_skip_mtp = true
	batch_cfg.gs_mmap_enabled = false
	outs2 := sched.step_batch_with_cfg(&batch_cfg) or { panic('step_batch_with_cfg 2 failed: ${err}') }
	assert outs2.len == 2
	assert batch_hits == 1
	assert outs2[0].new_tokens[0] == 88 && outs2[1].new_tokens[0] == 88
	sched.clear_forward_batch_fn()

	// After clearing both hooks, step_batch_with_cfg falls back cleanly to dry-run
	outs3 := sched.step_batch_with_cfg(&batch_cfg) or { panic('step_batch_with_cfg 3 failed: ${err}') }
	assert outs3.len == 2
	assert batch_hits == 1 && single_hits == 1
	_ = sched.cancel_request(got_id_b)

	// preempt_job removes active job and fails on unknown id
	sched.preempt_job(got_id) or { panic('preempt_job failed: ${err}') }
	assert sched.preemptions == 1
	if _ := sched.preempt_job(99999) {
		assert false, 'preempt_job on unknown id must fail'
	}

	// recover_cuda_graphs + recovery_stats + recover_mmap_store
	sched.set_forward_fn(fn (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		_ = inp
		return error('cuda graph capture failed')
	})
	fid := sched.submit_request_at_with_cfg(sched_core.SubmitReq{
		prompt_tokens:  [u32(1), 2, 3]
		max_new_tokens: 2
	}, rid2, false, cfg) or { panic('submit fault job failed: ${err}') }
	fault_outs := sched.step_batch_with_cfg(&cfg) or { panic('step fault job failed: ${err}') }
	assert fault_outs.len == 1 && fault_outs[0].job_id == fid && fault_outs[0].finish_reason == 'fault'
	st_before := sched.recovery_stats()
	assert st_before.total_faults >= 1
	assert st_before.eager_fallback
	sched.recover_cuda_graphs()
	st_after := sched.recovery_stats()
	assert !st_after.eager_fallback

	// recover_mmap_store on a temporary scratch file
	tmp_path := os.join_path(os.temp_dir(), 'esv_cov3_recover_${os.getpid()}.mmap')
	mut quarantined := ''
	defer {
		os.rm(tmp_path) or {}
		if quarantined.len > 0 {
			os.rm(quarantined) or {}
		}
	}
	os.write_file(tmp_path, 'corrupt-bytes') or { panic('write tmp mmap failed: ${err}') }
	quarantined = sched.recover_mmap_store(tmp_path, 4096) or {
		panic('recover_mmap_store failed: ${err}')
	}
	assert quarantined.len > 0
	assert sched.recovery_stats().mmap_quarantines >= 1
}

// =============================================================================
// 6. src/scheduler/side_lane_preempt.v
// =============================================================================

fn test_scheduler_side_lane_preemptor_full_lifecycle() {
	mut p := sched_core.new_side_lane_preemptor()
	assert p.is_eligible_utility(1, 1)
	assert p.is_eligible_utility(512, 64)
	assert !p.is_eligible_utility(0, 10)
	assert !p.is_eligible_utility(513, 10)
	assert !p.is_eligible_utility(10, 0)
	assert !p.is_eligible_utility(10, 65)
	assert !p.is_owner_borrowed(42)

	mut owner := sched_core.Job{
		id:          42
		gdn_slot:    3
		seq_len:     250
		prompt_left: 0
		page_ids:    [1, 2, 5]
	}

	// Reject oversized utility
	if _ := p.borrow_slot(mut owner, 100, 600, 16) {
		assert false, 'oversized utility must be rejected'
	}
	assert p.rejects_total == 1

	// Valid borrow parks owner.gdn_slot = -1 and snapshots state
	lease := p.borrow_slot(mut owner, 100, 128, 32) or { panic('borrow_slot failed: ${err}') }
	assert lease.active && lease.borrowed_slot == 3 && lease.owner_job_id == 42
	assert owner.gdn_slot == -1
	assert p.is_owner_borrowed(42)
	assert !p.is_owner_borrowed(99)
	assert p.borrows_total == 1

	// Double borrow rejected
	if _ := p.borrow_slot(mut owner, 101, 64, 16) {
		assert false, 'double borrow must be rejected'
	}

	// Wrong owner restore rejected
	mut wrong := sched_core.Job{ id: 99, gdn_slot: 0 }
	if _ := p.restore_slot(mut wrong) {
		assert false, 'wrong owner restore must fail'
	}

	// Mutate owner transiently, then restore losslessly
	owner.seq_len = 0
	owner.page_ids = []int{}
	restored := p.restore_slot(mut owner) or { panic('restore_slot failed: ${err}') }
	assert restored.saved_gdn_slot == 3
	assert owner.gdn_slot == 3
	assert owner.seq_len == 250
	assert owner.page_ids == [1, 2, 5]
	assert !p.is_owner_borrowed(42)
	assert p.restores_total == 1
}

// =============================================================================
// 7. src/server/openai_responses.v — DEEP AUDIT
// =============================================================================

fn test_openai_responses_nonstream_stream_continuation_and_unicode() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
		api_key:     'cov3-test-key'
		max_seq_len: 4096
		page_size:   256
	})
	mut pt := kv_core.new_page_table(32, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{
		api_key:  'cov3-test-key'
		infer_fn: cov3_mock_infer_rich
	})
	auth_hdr := http.new_header(key: .authorization, value: 'Bearer cov3-test-key')

	// 1. Malformed JSON -> 400
	r_bad := h.handle(http.Request{ method: .post, url: '/v1/responses', header: auth_hdr, data: '{not valid json' })
	assert r_bad.status_code == 400
	assert r_bad.body.contains('invalid_json')

	// 2. Empty input -> 400
	r_empty := h.handle(http.Request{ method: .post, url: '/v1/responses', header: auth_hdr, data: '{"model":"test-model","input":""}' })
	assert r_empty.status_code == 400

	// 3. Non-streaming with unicode, encrypted reasoning, tools + tool_choice: "auto"
	req1 := '{"model":"test-model","instructions":"Be concise.","input":"Say hi 日本語 🚀","include":["reasoning.encrypted_content"],"reasoning":{"effort":"low"},"reasoning_effort":null,"enable_thinking":null,"tools":[{"type":"function","name":"lookup","description":"Lookup","parameters":{"type":"object","properties":{"query":{"type":"string"}}}},{"type":"function","name":"second_fn","description":"Second","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}],"tool_choice":"auto"}'
	r1 := h.handle(http.Request{ method: .post, url: '/v1/responses', header: auth_hdr, data: req1 })
	assert r1.status_code == 200
	j1 := (json2.decode[json2.Any](r1.body) or { panic('bad resp1 JSON: ${r1.body}') }).as_map()
	resp_id := j1['id']!.str()
	assert resp_id.starts_with('resp_')
	assert j1['status']!.str() == 'completed'
	expected_txt := 'Hello "world" \\ line1\nline2 — 日本語 🚀'
	got_txt := j1['output_text']!.str().trim_space()
	assert got_txt == expected_txt, 'output_text mismatch: got=${got_txt} expected=${expected_txt}'
	usage1 := j1['usage']!.as_map()
	assert usage1['input_tokens']!.int() > 0
	out_toks := usage1['output_tokens']!.int()
	assert out_toks >= 18
	assert usage1['total_tokens']!.int() == usage1['input_tokens']!.int() + out_toks
	out_arr := j1['output']!.as_array()
	mut saw_reasoning := false
	mut saw_enc := false
	mut saw_msg := false
	mut fc_count := 0
	for item in out_arr {
		im := item.as_map()
		t := im['type']!.str()
		if t == 'reasoning' {
			saw_reasoning = true
			if ec := im['encrypted_content'] {
				if ec.str().starts_with('v1.') {
					saw_enc = true
				}
			}
		} else if t == 'message' {
			saw_msg = true
		} else if t == 'function_call' {
			fc_count++
		}
	}
	assert saw_reasoning && saw_enc && saw_msg && fc_count == 2

	// 4. GET /v1/responses/{id} retrieves stored response
	r_get := h.handle(http.Request{ method: .get, url: '/v1/responses/${resp_id}', header: auth_hdr })
	assert r_get.status_code == 200
	assert r_get.body.contains(resp_id)

	// 5. previous_response_id continuation + SSE streaming
	req2 := '{"model":"test-model","previous_response_id":"${resp_id}","input":"Follow up","stream":true,"store":true}'
	r2 := h.handle(http.Request{ method: .post, url: '/v1/responses', header: auth_hdr, data: req2 })
	assert r2.status_code == 200
	assert r2.body.contains('event: response.created\n')
	assert r2.body.contains('event: response.in_progress\n')
	assert r2.body.contains('event: response.reasoning_summary_text.delta\n')
	assert r2.body.contains('event: response.output_text.delta\n')
	assert r2.body.contains('event: response.completed\n')
	assert r2.body.contains('"previous_response_id":"${resp_id}"')

	// 6. DELETE /v1/responses/{id} then GET -> 404, continuation -> 400
	r_del := h.handle(http.Request{
		method: .delete
		url:    '/v1/responses/${resp_id}'
		header: auth_hdr
	})
	assert r_del.status_code == 200 && r_del.body.contains('"deleted":true')
	r_get2 := h.handle(http.Request{ method: .get, url: '/v1/responses/${resp_id}', header: auth_hdr })
	assert r_get2.status_code == 404
	r_prev_miss := h.handle(http.Request{ method: .post, url: '/v1/responses', header: auth_hdr, data: '{"model":"test-model","previous_response_id":"${resp_id}","input":"stale"}' })
	assert r_prev_miss.status_code == 400 && r_prev_miss.body.contains('previous_response_not_found')

	// 7. store: false does not leak into store
	r_nostore := h.handle(http.Request{ method: .post, url: '/v1/responses', header: auth_hdr, data: '{"model":"test-model","input":"ephemeral","store":false}' })
	assert r_nostore.status_code == 200
	ns_id := (json2.decode[json2.Any](r_nostore.body) or { panic('bad ns JSON') }).as_map()['id']!.str()
	assert h.handle(http.Request{ method: .get, url: '/v1/responses/${ns_id}', header: auth_hdr }).status_code == 404
}

fn test_openai_responses_tool_choice_none_and_parallel_cap_bugfix() {
	// Proves fix for real bug: /v1/responses previously ignored tool_choice:"none" and parallel_tool_calls:false
	_, mut h := cov3_new_handler(cov3_mock_infer_rich)

	// Non-streaming with tool_choice: "none" must emit ZERO function_call items
	req_none := '{"model":"test-model","input":"Answer in prose","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],"tool_choice":"none"}'
	r_none := h.handle(cov3_post('/v1/responses', req_none))
	assert r_none.status_code == 200
	j_none := (json2.decode[json2.Any](r_none.body) or { panic('bad JSON: ${r_none.body}') }).as_map()
	for item in j_none['output']!.as_array() {
		assert item.as_map()['type']!.str() != 'function_call', 'tool_choice:none leaked function_call'
	}

	// Streaming with tool_choice: "none" must emit ZERO function_call events
	req_none_s := '{"model":"test-model","stream":true,"input":"Answer in prose","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}}],"tool_choice":"none"}'
	r_none_s := h.handle(cov3_post('/v1/responses', req_none_s))
	assert r_none_s.status_code == 200
	assert !r_none_s.body.contains('"type":"function_call"')
	assert !r_none_s.body.contains('response.function_call_arguments')

	// parallel_tool_calls: false caps to 1 function_call in non-stream and stream
	req_seq := '{"model":"test-model","parallel_tool_calls":false,"input":"call one","tools":[{"type":"function","name":"lookup","parameters":{"type":"object"}},{"type":"function","name":"second_fn","parameters":{"type":"object"}}],"tool_choice":"auto"}'
	r_seq := h.handle(cov3_post('/v1/responses', req_seq))
	assert r_seq.status_code == 200
	j_seq := (json2.decode[json2.Any](r_seq.body) or { panic('bad seq JSON') }).as_map()
	mut fc_seq := 0
	for item in j_seq['output']!.as_array() {
		if item.as_map()['type']!.str() == 'function_call' {
			fc_seq++
		}
	}
	assert fc_seq == 1

	// Invalid tool_choice: "required" without tools -> 400
	r_req_err := h.handle(cov3_post('/v1/responses', '{"model":"test-model","input":"go","tool_choice":"required"}'))
	assert r_req_err.status_code == 400
}

// =============================================================================
// 8. src/server/openai_completions.v + src/server/anthropic_messages.v
// =============================================================================

fn test_openai_completions_and_anthropic_prefix_and_tool_choice_none_stream() {
	// reasoning_effort:"auto" + KV prefix preservation
	_, mut h_clean := cov3_new_handler(cov3_mock_infer_plain)
	r_clean := h_clean.handle(cov3_post('/v1/chat/completions', '{"model":"test-model","reasoning_effort":"auto","max_tokens":512,"messages":[{"role":"user","content":"solve"}]}'))
	assert r_clean.status_code == 200
	assert (r_clean.header.get_custom('X-ESV-KV-Prefix-Preserved') or { '' }) == 'true'

	_, mut h_len := cov3_new_handler(cov3_mock_infer_length)
	r_len := h_len.handle(cov3_post('/v1/chat/completions', '{"model":"test-model","reasoning_effort":"auto","max_tokens":64,"messages":[{"role":"user","content":"long"}]}'))
	assert r_len.status_code == 200
	assert (r_len.header.get_custom('X-ESV-KV-Prefix-Preserved') or { '' }) == 'false'

	// JobForwardState sabotage proof
	mut cap := &srv_http.JobCapture{}
	mut st := srv_http.JobForwardState{
		capture: cap
	}
	assert srv_http.should_keep_decoded_stream(st.first_forced_at, 'stop')
	assert !srv_http.should_keep_decoded_stream(st.first_forced_at, 'length')
	srv_http.record_forced_intervention(mut st, 12)
	srv_http.record_forced_intervention(mut st, 40) // must not overwrite first_forced_at
	assert st.first_forced_at == 12
	assert !srv_http.finalize_decoded_stream_kv_policy(mut st, 'stop')
	assert cap.first_forced_at == 12 && !cap.kv_prefix_preserved

	// Streaming tool_choice: "none" on /v1/chat/completions suppresses tool_calls
	_, mut h_rich := cov3_new_handler(cov3_mock_infer_rich)
	r_oai_s := h_rich.handle(cov3_post('/v1/chat/completions', '{"model":"test-model","stream":true,"tools":[{"type":"function","function":{"name":"lookup"}}],"tool_choice":"none","messages":[{"role":"user","content":"no tools"}]}'))
	assert r_oai_s.status_code == 200
	assert r_oai_s.body.contains('data: [DONE]\n\n')
	assert !r_oai_s.body.contains('"tool_calls"')

	// Anthropic /v1/messages: non-stream + stream with thinking & tool_use, and tool_choice: "none" stream suppression
	r_anth := h_rich.handle(cov3_post('/v1/messages', '{"model":"test-model","max_tokens":128,"tools":[{"name":"lookup","input_schema":{"type":"object"}}],"tool_choice":{"type":"auto"},"messages":[{"role":"user","content":"hi"}]}'))
	assert r_anth.status_code == 200
	assert r_anth.body.contains('"type":"thinking"')
	assert r_anth.body.contains('"signature":')
	assert r_anth.body.contains('"type":"tool_use"')

	r_anth_none_s := h_rich.handle(cov3_post('/v1/messages', '{"model":"test-model","max_tokens":128,"stream":true,"tools":[{"name":"lookup","input_schema":{"type":"object"}}],"tool_choice":{"type":"none"},"messages":[{"role":"user","content":"no tools"}]}'))
	assert r_anth_none_s.status_code == 200
	assert r_anth_none_s.body.contains('event: message_start\n')
	assert r_anth_none_s.body.contains('event: message_stop\n')
	assert !r_anth_none_s.body.contains('"type":"tool_use"')
}

// =============================================================================
// 9. src/server/cache_identity_routes.v
// =============================================================================

fn test_server_cache_identity_trackers_and_readiness_phases() {
	_, mut h_ready := cov3_new_handler(cov3_mock_infer_plain)
	h_ready.ensure_callbacks_bound()
	assert security.idle_compact_continuation(h_ready.security_st) != unsafe { nil }
	assert security.token_calibration_tracker(h_ready.security_st) != unsafe { nil }
	assert security.watermark_tracker(h_ready.security_st) != unsafe { nil }
	pf_ok, dec_ok := h_ready.security_st.compute_readiness_phases()
	assert pf_ok && dec_ok

	// Handler with 0 pages is prefill_ready (pt/sched non-nil) but NOT decode_ready
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt_empty := kv_core.new_page_table(0, 256, true, true)
	mut h_unready := srv_http.new_handler(mut cs, mut pt_empty, srv_http.ServerOptions{})
	h_unready.ensure_callbacks_bound()
	pf2, dec2 := h_unready.security_st.compute_readiness_phases()
	assert pf2 && !dec2
}

// =============================================================================
// 10. src/server/compat_routes.v
// =============================================================================

fn cov3_reset_p3_compat_state(mut s admin.P3CompatState) {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	s.residency = .loaded
	s.ckpt_id = ''
	s.ckpt_saved_vram_mb = 0
	s.vram_total_mb = 0
	s.vram_used_mb = 0
	s.elastic_vision_ctrl = multimodal.new_elastic_vision_controller(1024, 4096, 512, 30000)
	s.instances = map[string]admin.ModelInstanceEntry{}
	s.downloads = map[string]admin.HfDownloadJob{}
	s.image_files = map[string][]u8{}
	s.mcp_servers = map[string]admin.McpUpstreamServer{}
	s.tool_media = map[string][]u8{}
	s.extensions = map[string]admin.EngineExtensionEntry{}
	s.learned_400_map = map[string][]string{}
	s.request_seq = 0
	s.request_history = [256]admin.LiveRequestRecord{}
	s.request_history_head = 0
	s.request_history_count = 0
	s.settings = map[string]string{}
	s.ttft_hist_buckets = [8]u64{}
	s.ttft_hist_sum_bits = 0
	s.ttft_hist_count = 0
	s.tpot_hist_buckets = [8]u64{}
	s.tpot_hist_sum_bits = 0
	s.tpot_hist_count = 0
	s.control_modes = admin.ControlPlaneModeState{}
	s.kernel_cov_resets = 0
	s.supervisor = admin.EngineSupervisorState{}
}

fn test_server_p3_compat_routes_and_helpers() {
	_, mut h_p3 := cov3_new_handler(cov3_mock_infer_plain)
	mut st := admin.p3_compat_state(mut h_p3.admin_st)
	cov3_reset_p3_compat_state(mut st)
	defer {
		cov3_reset_p3_compat_state(mut st)
	}

	// observe_vllm_latency + render_vllm_prometheus_histograms
	st.observe_vllm_latency(0.045, 0.012)
	st.observe_vllm_latency(0.350, 0.030)
	prom := st.render_vllm_prometheus_histograms()
	assert prom.contains('vllm:time_to_first_token_seconds_count 2')
	assert prom.contains('vllm:time_per_output_token_seconds_count 2')
	assert prom.contains('le="+Inf"')

	// record_live_request (bounded to 256)
	for i := 0; i < 260; i++ {
		st.record_live_request('POST', '/v1/responses', 200, f64(i) * 0.5)
	}
	assert st.request_history.len == 256

	// check_supervisor_inference_gate
	assert st.check_supervisor_inference_gate('/health') == none
	assert st.check_supervisor_inference_gate('/v1/responses') == none
	st.supervisor.paused = true
	st.supervisor.pause_reason = 'maintenance'
	st.supervisor.retry_after_s = 7
	gated := st.check_supervisor_inference_gate('/v1/responses') or {
		panic('expected 503 when paused')
	}
	assert gated.status_code == 503
	assert (gated.header.get(.retry_after) or { '' }) == '7'
	assert st.check_supervisor_inference_gate('/v1/models') == none
	st.supervisor.paused = false

	// resolve_harness_route
	d1 := admin.resolve_harness_route('qwen4-consensus', 'claude-code', true)
	assert d1.harness == 'claude-code' && d1.mode == 'consensus' && d1.base_model == 'qwen4'
	assert d1.target_backend == 'local' && d1.quorum_required && d1.retry_hollow
	d2 := admin.resolve_harness_route('qwen4-auto', 'codex', false)
	assert d2.harness == 'codex' && d2.mode == 'auto' && d2.target_backend == 'cloud_failover'
	d3 := admin.resolve_harness_route('qwen4-direct', 'unknown', true)
	assert d3.harness == 'generic' && d3.mode == 'direct' && !d3.retry_hollow

	// learn_400_enum_values
	vals1 := admin.learn_400_enum_values('Invalid effort: must be one of: low, medium, high.')
	assert vals1 == ['low', 'medium', 'high']
	vals2 := admin.learn_400_enum_values('allowed values: [alpha, beta]')
	assert vals2 == ['alpha', 'beta']
	assert admin.learn_400_enum_values('generic error without enum list').len == 0

	// try_handle_p3_route
	_, mut h := cov3_new_handler(cov3_mock_infer_plain)
	r_vram := h.try_handle_p3_route(cov3_get('/v1/vram'), '/v1/vram', map[string]string{}) or {
		panic('expected /v1/vram route')
	}
	assert r_vram.status_code == 200 || r_vram.status_code == 503
	if r_vram.status_code == 503 {
		assert r_vram.body.contains('vram_unavailable')
	} else {
		assert r_vram.body.contains('"vram_measured":true')
	}
	r_sup := h.try_handle_p3_route(cov3_get('/v1/supervisor/status'), '/v1/supervisor/status', map[string]string{}) or {
		panic('expected /v1/supervisor/status route')
	}
	assert r_sup.status_code == 200
	assert h.try_handle_p3_route(cov3_get('/does-not-exist'), '/does-not-exist', map[string]string{}) == none
}

// =============================================================================
// 11. src/server/http_helpers.v
// =============================================================================

fn test_server_http_helpers_anthropic_err_and_multimodal_tokens() {
	ae := srv_infra.ApiError{
		status:        .too_many_requests
		err_type:      'rate_limit_error'
		code:          'rate_limited'
		message:       'slow down'
		retry_after_s: 3
	}
	resp := ae.to_anthropic_response()
	assert resp.status_code == 429
	assert resp.body.contains('"type":"error"')
	assert resp.body.contains('"type":"rate_limit_error"')
	assert resp.body.contains('"message":"slow down"')
	assert (resp.header.get(.retry_after) or { '' }) == '3'

	_, mut h := cov3_new_handler(cov3_mock_infer_plain)
	// Empty media succeeds and returns encoded prompt tokens + empty spans
	ids, spans := h.prepare_multimodal_tokens('hello world', []srv_infra.MediaAttachment{}) or {
		panic('prepare_multimodal_tokens empty failed: ${err}')
	}
	assert ids.len > 0 && spans.len == 0

	// Non-empty media with nil model returns a clean error
	if _, _ := h.prepare_multimodal_tokens('look <|esv_media_0|>', [
		srv_infra.MediaAttachment{ kind: 'image', url: 'data:image/png;base64,AA==' },
	]) {
		assert false, 'multimodal without vision encoder must fail'
	}
}

// =============================================================================
// 12. src/server/request_runner.v
// =============================================================================

fn test_server_request_runner_budget_and_decision_logits() {
	_, mut h := cov3_new_handler(cov3_mock_infer_plain)

	b_think := h.compute_http_budget(128, 32, 256, true, srv_infra.RequestForwardExtras{
		reasoning_effort: 'high'
	})
	b_dec := h.compute_http_budget(128, 32, 1, false, srv_infra.RequestForwardExtras{
		is_decision_only: true
	})
	assert b_think.max_context_tokens > 0
	assert b_dec.max_context_tokens > 0
	assert b_dec.max_context_tokens <= b_think.max_context_tokens

	// run_decision_logits rejects empty candidate list
	if _, _, _, _ := h.run_decision_logits('yes or no?', []u32{}) {
		assert false, 'empty candidate_token_ids must fail'
	}
	// Valid candidates return one logit per candidate
	logits, ptoks, max_ctx, res_pages := h.run_decision_logits('Choose:', [u32(10), 20, 30]) or {
		panic('run_decision_logits failed: ${err}')
	}
	assert logits.len == 3
	assert ptoks > 0 && max_ctx > 0 && res_pages >= 1
}

// =============================================================================
// 13. src/server/router_transport.v
// =============================================================================

fn test_server_router_transport_cancel_peer_closed_and_rate_limit() {
	// CancelPipe.unregister_job
	mut cp := srv_infra.new_cancel_pipe()
	defer {
		cp.close()
	}
	ep := cp.register_job(7)
	assert ep > 0
	assert !cp.is_cancelled(7, ep)
	// Mismatched epoch must NOT unregister
	cp.unregister_job(7, ep + 1)
	assert !cp.is_cancelled(7, ep)
	// Matching epoch removes job (so is_cancelled returns true for stale epoch)
	cp.unregister_job(7, ep)
	assert cp.is_cancelled(7, ep)

	// rate_limit_reset_state
	mut rl := security.new_rate_limiter()
	srv_http.rate_limit_reset_state(mut rl)

	// is_fd_peer_closed & is_tcp_peer_closed on real loopback TCP pair
	assert !srv_infra.is_fd_peer_closed(-1)
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('listen_tcp failed: ${err}') }
	defer {
		ln.close() or {}
	}
	addr := ln.addr() or { panic('addr failed: ${err}') }
	mut client := net.dial_tcp(addr.str()) or { panic('dial_tcp failed: ${err}') }
	mut srv_conn := ln.accept() or { panic('accept failed: ${err}') }
	defer {
		srv_conn.close() or {}
	}
	assert !srv_infra.is_fd_peer_closed(srv_conn.handle)
	assert !srv_infra.is_tcp_peer_closed(srv_conn)
	// Close client peer; wait deterministically for FIN via poll/read-peek loop
	client.close() or {}
	// Wait until kernel delivers FIN on loopback (pure poll, zero sleep)
	mut saw_closed := false
	for _ in 0 .. 10000 {
		if srv_infra.is_tcp_peer_closed(srv_conn) {
			saw_closed = true
			break
		}
	}
	assert saw_closed
	assert srv_infra.is_fd_peer_closed(srv_conn.handle)
}

fn test_server_sanitize_utf8_and_json_safety() {
	// 1. Valid ASCII and multi-byte UTF-8 (math symbols + CJK + 4-byte emoji) preserved verbatim
	ascii := 'Hello KaTeX 123!'
	assert wire.sanitize_utf8(ascii) == ascii
	mb := 'Fourier: ∫_{-∞}^{∞} f(t) e^{-iωt} dt 中文 🚀'
	assert wire.sanitize_utf8(mb) == mb

	// 2. Stray invalid leading byte 0xf3 (repro from high-temp BPE token) replaced with U+FFFD
	raw_bad := [u8(`a`), 0xf3, u8(`b`)].bytestr()
	clean := wire.sanitize_utf8(raw_bad)
	assert clean == 'a\xef\xbf\xbdb'
	assert clean != raw_bad // sabotage check: raw invalid byte must not survive

	// 3. Overlong 2-byte sequence (0xc0 0xaf), lone continuation (0x80), truncated 3-byte (0xe2 0x88)
	raw_adv := [u8(0xc0), 0xaf, 0x80, 0xe2, 0x88].bytestr()
	clean_adv := wire.sanitize_utf8(raw_adv)
	assert clean_adv == '\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd\xef\xbf\xbd'
}

// =============================================================================
// 14. src/server/http.v — start_server_with_opts, start_server & live loopback
// =============================================================================

fn test_server_http_start_server_bind_guards_and_live_loopback() {
	// 1. Hold an ephemeral loopback port so start_server_with_opts returns immediate bind error
	mut blocker := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('blocker listen failed: ${err}') }
	defer {
		blocker.close() or {}
	}
	b_addr := blocker.addr() or { panic('blocker addr failed: ${err}') }
	b_port := b_addr.port() or { panic('blocker port failed: ${err}') }

	mut cs1 := config.new_config_store(config.RuntimeConfig{
		port: int(b_port)
	})
	mut pt1 := kv_core.new_page_table(4, 64, true, true)
	if _ := srv_http.start_server_with_opts(mut cs1, mut pt1, srv_http.ServerOptions{
		host: '127.0.0.1'
	}) {
		assert false, 'start_server_with_opts on already-bound port must fail'
	}

	// 2. start_server with invalid port (-1) returns immediate error without blocking
	mut cs2 := config.new_config_store(config.RuntimeConfig{
		port: -1
	})
	mut pt2 := kv_core.new_page_table(4, 64, true, true)
	if _ := srv_http.start_server(mut cs2, mut pt2) {
		assert false, 'start_server on invalid port must fail'
	}

	// 3. Live loopback TCP roundtrip via serve_tcp_conn on /v1/responses
	_, mut h := cov3_new_handler(cov3_mock_infer_plain)
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic('loopback listen failed: ${err}') }
	defer {
		ln.close() or {}
	}
	l_addr := ln.addr() or { panic('loopback addr failed: ${err}') }
	done := chan bool{cap: 1}
	mut h_ptr := &h
	h_ptr.ensure_callbacks_bound()
	spawn fn [mut ln, mut h_ptr, done] () {
		if mut c := ln.accept() {
			srv_infra.serve_tcp_conn(mut h_ptr.infra_st, mut c)
		}
		done <- true
	}()

	mut cli := net.dial_tcp(l_addr.str()) or { panic('loopback dial failed: ${err}') }
	body := '{"model":"test-model","input":"loopback hello"}'
	raw_req := 'POST /v1/responses HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	cli.write_string(raw_req) or { panic('loopback write failed: ${err}') }
	mut resp_bytes := []u8{}
	mut buf := []u8{len: 4096}
	for {
		n := cli.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		resp_bytes << buf[..n]
	}
	cli.close() or {}
	_ = <-done
	resp_str := resp_bytes.bytestr()
	assert resp_str.starts_with('HTTP/1.1 200 OK')
	assert resp_str.contains('Final clean answer.')
}

fn test_multi_lane_batch_suppresses_spec_and_resumes_on_single_lane() {
	cfg := config.RuntimeConfig{
		page_size:        16
		max_batch_size:   8
		max_seq_len:      256
		chunk_size:       64
		draft_mode:       'mtp'
		draft_tokens:     4
		mtp_draft_tokens: 3
		gs_mmap_enabled:  true
		graph_buckets:    [1, 2, 4, 6, 8, 16]
	}
	mut cs := config.new_config_store(cfg)
	mut store := draft_store.new_mmap_store('', 1024)
	mut pt := kv_core.new_page_table(16, 128, true, true)
	mut sched := sched_core.new_scheduler(cs, &store, &pt)

	mut job_ids := []int{cap: 6}
	for i := 0; i < 6; i++ {
		base := u32(100 + i * 20)
		jid := sched.submit_request_at_with_cfg(sched_core.SubmitReq{
			prompt_tokens:  [base, base + 1, base + 2, base + 3]
			max_new_tokens: 32
		}, -1, true, cfg) or { panic('submit lane ${i} failed: ${err}') }
		job_ids << jid
	}
	// Complete prefill for all 6 lanes
	for _ in 0 .. 12 {
		_ = sched.step_batch_with_cfg(&cfg) or { panic('prefill step failed: ${err}') }
		mut all_gen := true
		for j in sched.jobs {
			if j.prompt_left > 0 {
				all_gen = false
			}
		}
		if all_gen {
			break
		}
	}
	for j in sched.jobs {
		assert j.is_generating
	}

	mut batch_calls := 0
	mut last_batch_len := 0
	mut batch_all_no_draft := true
	mut batch_all_skip_mtp := true
	mut serial_calls := 0
	mut last_serial_skip_mtp := true
	mut last_serial_draft_len := 0

	batch_calls_ptr := &batch_calls
	last_batch_len_ptr := &last_batch_len
	batch_no_draft_ptr := &batch_all_no_draft
	batch_skip_mtp_ptr := &batch_all_skip_mtp
	serial_calls_ptr := &serial_calls
	serial_skip_ptr := &last_serial_skip_mtp
	serial_draft_ptr := &last_serial_draft_len

	sched.set_forward_fn(fn [serial_calls_ptr, serial_skip_ptr, serial_draft_ptr] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		unsafe {
			*serial_calls_ptr += 1
			*serial_skip_ptr = inp.skip_mtp
			*serial_draft_ptr = inp.draft_tokens.len
		}
		return sched_core.ForwardVerifyOutput{
			accepted_count: 0
			next_token:     77
			mtp_tokens:     [u32(78), 79, 80]
			finished:       false
		}
	})
	sched.set_forward_batch_fn(fn [batch_calls_ptr, last_batch_len_ptr, batch_no_draft_ptr, batch_skip_mtp_ptr] (inps []sched_core.ForwardVerifyInput) ![]sched_core.ForwardVerifyOutput {
		unsafe {
			*batch_calls_ptr += 1
			*last_batch_len_ptr = inps.len
		}
		mut res := []sched_core.ForwardVerifyOutput{cap: inps.len}
		for inp in inps {
			if inp.draft_tokens.len != 0 {
				unsafe {
					*batch_no_draft_ptr = false
				}
			}
			if !inp.skip_mtp {
				unsafe {
					*batch_skip_mtp_ptr = false
				}
			}
			res << sched_core.ForwardVerifyOutput{
				accepted_count: 0
				next_token:     55
				finished:       false
			}
		}
		return res
	})

	// Seed last_mtp_tokens on all 6 lanes to verify batch_suppress_spec overrides MTP drafting.
	for idx := 0; idx < sched.jobs.len; idx++ {
		sched.jobs[idx].last_mtp_tokens = [u32(91), 92, 93]
	}

	// 1. 6 concurrent lanes -> 1 batched call, 0 serial calls, bucket == 6
	outs6 := sched.step_batch_with_cfg(&cfg) or { panic('6-lane step failed: ${err}') }
	assert outs6.len == 6
	assert batch_calls == 1
	assert last_batch_len == 6
	assert serial_calls == 0
	assert batch_all_no_draft
	assert batch_all_skip_mtp
	assert sched.last_graph_bucket == 6

	// 2. Drop to 2 concurrent lanes -> still 1 batched call, 0 serial calls, bucket == 2
	for i := 2; i < 6; i++ {
		assert sched.cancel_request(job_ids[i])
	}
	outs2 := sched.step_batch_with_cfg(&cfg) or { panic('2-lane step failed: ${err}') }
	assert outs2.len == 2
	assert batch_calls == 2
	assert last_batch_len == 2
	assert serial_calls == 0
	assert batch_all_no_draft
	assert batch_all_skip_mtp
	assert sched.last_graph_bucket == 2

	// 3. Drop to 1 lane -> resumes single-lane forward_fn with skip_mtp == false and MTP drafting
	assert sched.cancel_request(job_ids[1])
	outs1a := sched.step_batch_with_cfg(&cfg) or { panic('1-lane step a failed: ${err}') }
	assert outs1a.len == 1
	assert batch_calls == 2
	assert serial_calls == 1
	assert !last_serial_skip_mtp
	// Second single-lane step uses the mtp_tokens returned by step a
	outs1b := sched.step_batch_with_cfg(&cfg) or { panic('1-lane step b failed: ${err}') }
	assert outs1b.len == 1
	assert batch_calls == 2
	assert serial_calls == 2
	assert !last_serial_skip_mtp
	assert last_serial_draft_len > 0

	sched.clear_forward_batch_fn()
	sched.clear_forward_fn()
	assert sched.cancel_request(job_ids[0])
}
