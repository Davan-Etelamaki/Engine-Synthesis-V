// Scope: Regression test for http_batch_forward.v parity vs http_forward_single.v.
// Targets: batch_lane_eligible_for_multi, CancelPipe gating, heterogeneous decision-only routing,
// template/mrope exclusion, and NemoChonk initial-restore prefix sync inside build_batch_forward_fn.
// Invariants: weight_edits, image_spans, has_tpl, and has_trigger_fsm lanes never enter bsz>=2 decode;
// decision-only candidate logprobs share bsz=2 safely with normal lanes without corrupting peer state;
// NemoChonk bsz>=2 initial-restore batches pass when dsa_kv_lens match and fail closed on mismatch.
module server

import cognition
import config
import draft
import kv
import model
import scheduler
import storage
import substrate
import tokenizer

fn test_batch_lane_eligible_for_multi_exclusions() {
	// Clean normal job passes eligibility.
	clean := JobForwardState{}
	assert batch_lane_eligible_for_multi(&clean)

	// Decision-only candidate logprobs still allowed in multi-lane decode.
	decision := JobForwardState{
		want_logprobs:       true
		is_decision_only:    true
		candidate_token_ids: [u32(10), u32(20)]
	}
	assert batch_lane_eligible_for_multi(&decision)

	// High-risk parity gaps MUST be excluded from bsz >= 2 batching.
	with_edits := JobForwardState{
		weight_edits: [model.EphemeralUnitEdit{
			layer: 0
		}]
	}
	assert !batch_lane_eligible_for_multi(&with_edits), 'weight_edits must exclude lane from batch'

	with_images := JobForwardState{
		image_spans: [model.ImageEmbedSpan{
			start_pos:  1
			num_tokens: 4
		}]
	}
	assert !batch_lane_eligible_for_multi(&with_images), 'image_spans must exclude lane from batch'

	with_trigger := JobForwardState{
		has_trigger_fsm: true
	}
	assert !batch_lane_eligible_for_multi(&with_trigger), 'has_trigger_fsm must exclude lane from batch'

	// Existing exclusions remain enforced.
	assert !batch_lane_eligible_for_multi(&JobForwardState{
		has_loopcd_omega: true
	})
	assert !batch_lane_eligible_for_multi(&JobForwardState{
		has_loopcd_ref: true
	})
	assert !batch_lane_eligible_for_multi(&JobForwardState{
		logit_bias: {
			1: f32(0.5)
		}
	})
	assert !batch_lane_eligible_for_multi(&JobForwardState{
		want_logprobs: true
	})
	assert !batch_lane_eligible_for_multi(&JobForwardState{
		prompt_logprobs_n: 1
	})
	assert !batch_lane_eligible_for_multi(&JobForwardState{
		has_gbnf: true
	})
	assert !batch_lane_eligible_for_multi(&JobForwardState{
		has_tpl: true
	})
	assert !batch_lane_eligible_for_multi(&JobForwardState{
		tag_gbnf_grammars: {
			'tool': cognition.GbnfGrammar{}
		}
	})
}

fn test_batch_forward_excludes_unsafe_lanes_and_skips_cancelled() {
	mut mdl := &model.Qwen4ExpModel{}
	mdl.cfg.max_batch_size = 4
	mdl.cfg.draft_mode = 'off'

	mut pt := kv.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut store := &draft.MmapStore{}
	mut sched := scheduler.new_scheduler(cs, store, pt)
	mut fwd_state := &LiveForwardState{
		jobs: map[int]JobForwardState{}
	}
	mut cancel_pipe := new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}

	// Register job 101 and immediately cancel it.
	ep_cancel := cancel_pipe.register_job(101)
	assert cancel_pipe.signal_cancel(101, ep_cancel)
	fwd_state.jobs[101] = JobForwardState{
		kv_synced_len: 3
		cancel_epoch:  ep_cancel
	}
	// Job 102 is active and has weight_edits; it must be routed to single-job fwd.
	fwd_state.jobs[102] = JobForwardState{
		kv_synced_len: 3
		weight_edits:  [model.EphemeralUnitEdit{
			layer: 0
		}]
	}
	// Job 103 is active and clean; with job 102 excluded, elig_orig_idx.len < 2 so it runs via fwd.
	fwd_state.jobs[103] = JobForwardState{
		kv_synced_len: 3
	}

	mut watchdog := &substrate.KernelCoverageWatchdog{}
	mut heat := &substrate.ExpertHeatTracker{}
	mut heat_map_val := substrate.new_expert_heatmap(1, 1)
	heat_map := &heat_map_val
	mut metrics := &ServerMetrics{}
	mut tel_bus := &TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	stub_fwd := fn (inp scheduler.ForwardVerifyInput) !scheduler.ForwardVerifyOutput {
		return scheduler.ForwardVerifyOutput{
			next_token: u32(inp.job_id)
		}
	}
	batch_fn := build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat, heat_map,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		stub_fwd)

	inps := [
		scheduler.ForwardVerifyInput{
			job_id:      101
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		scheduler.ForwardVerifyInput{
			job_id:      102
			gdn_slot:    1
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		scheduler.ForwardVerifyInput{
			job_id:      103
			gdn_slot:    2
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
	]
	outs := batch_fn(inps) or { panic('batch_fn failed unexpectedly: ${err.msg()}') }
	assert outs.len == 3
	// Cancelled job 101 must finish immediately without calling stub_fwd (next_token stays 0).
	assert outs[0].finished
	assert outs[0].next_token == 0
	// Active jobs 102 and 103 run safely via stub_fwd.
	assert !outs[1].finished
	assert outs[1].next_token == 102
	assert !outs[2].finished
	assert outs[2].next_token == 103
}

@[heap]
struct FallbackCounter {
mut:
	calls []int
}

fn test_batch_forward_hetero_decision_only_and_normal_lane() {
	mut mdl := &model.Qwen4ExpModel{}
	mdl.cfg.max_batch_size = 4
	mdl.cfg.draft_mode = 'off'

	mut pt := kv.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut store := &draft.MmapStore{}
	mut sched := scheduler.new_scheduler(cs, store, pt)
	mut fwd_state := &LiveForwardState{
		jobs: map[int]JobForwardState{}
	}
	mut cancel_pipe := new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}

	mut cap_dec := &JobCapture{}
	mut cap_norm := &JobCapture{}
	// Lane 0: decision-only candidate logprobs lane (eligible for bsz=2).
	fwd_state.jobs[201] = JobForwardState{
		kv_synced_len:       3
		want_logprobs:       true
		is_decision_only:    true
		candidate_token_ids: [u32(10), u32(25)]
		capture:             cap_dec
	}
	// Lane 1: normal decode lane (no logprobs, no candidates).
	fwd_state.jobs[202] = JobForwardState{
		kv_synced_len: 5
		rng_step:      2
		capture:       cap_norm
	}

	mut fb := &FallbackCounter{}
	mut watchdog := &substrate.KernelCoverageWatchdog{}
	mut heat := &substrate.ExpertHeatTracker{}
	mut heat_map_val := substrate.new_expert_heatmap(1, 1)
	heat_map := &heat_map_val
	mut metrics := &ServerMetrics{}
	mut tel_bus := &TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	stub_fwd := fn [mut fb] (inp scheduler.ForwardVerifyInput) !scheduler.ForwardVerifyOutput {
		fb.calls << inp.job_id
		return scheduler.ForwardVerifyOutput{
			next_token: u32(inp.job_id)
		}
	}
	batch_fn := build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat, heat_map,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		stub_fwd)

	inps := [
		scheduler.ForwardVerifyInput{
			job_id:      201
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		scheduler.ForwardVerifyInput{
			job_id:      202
			gdn_slot:    1
			prefix:      [u32(11), 12, 13, 14, 15, 16]
			loop_passes: 1
		},
	]
	outs := batch_fn(inps) or { panic('hetero bsz=2 failed unexpectedly: ${err.msg()}') }
	assert outs.len == 2
	// Both lanes executed in the batched bsz=2 forward path (zero fallback calls).
	assert fb.calls.len == 0, 'expected bsz=2 batch path, got fallback calls: ${fb.calls}'
	assert !outs[0].finished
	assert !outs[1].finished

	st_dec := fwd_state.jobs[201] or { panic('missing job 201') }
	st_norm := fwd_state.jobs[202] or { panic('missing job 202') }
	// Decision-only lane receives exact candidate logits slice in both job state and capture.
	assert st_dec.candidate_logits.len == 2
	assert cap_dec.candidate_logits.len == 2
	assert st_dec.kv_synced_len == 4
	assert st_dec.decoded_tokens == 1
	assert st_dec.rng_step == 2
	// Normal peer lane retains zero candidate logits and independent state progression.
	assert st_norm.candidate_logits.len == 0
	assert cap_norm.candidate_logits.len == 0
	assert st_norm.kv_synced_len == 6
	assert st_norm.decoded_tokens == 1
	assert st_norm.rng_step == 3

	// Contrast: non-decision want_logprobs=true lane MUST be excluded from bsz=2 and fall back.
	fwd_state.jobs[203] = JobForwardState{
		kv_synced_len: 3
		want_logprobs: true
	}
	fwd_state.jobs[204] = JobForwardState{
		kv_synced_len: 5
	}
	inps_excl := [
		scheduler.ForwardVerifyInput{
			job_id:      203
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		scheduler.ForwardVerifyInput{
			job_id:      204
			gdn_slot:    1
			prefix:      [u32(11), 12, 13, 14, 15, 16]
			loop_passes: 1
		},
	]
	outs_excl := batch_fn(inps_excl) or { panic('excluded logprobs batch failed: ${err.msg()}') }
	assert outs_excl.len == 2
	assert fb.calls == [203, 204]
	assert outs_excl[0].next_token == 203
	assert outs_excl[1].next_token == 204
}

fn test_batch_forward_mrope_and_template_ff_exclusion_multistep() {
	mut mdl := &model.Qwen4ExpModel{}
	mdl.cfg.max_batch_size = 4
	mdl.cfg.draft_mode = 'off'

	mut pt := kv.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut store := &draft.MmapStore{}
	mut sched := scheduler.new_scheduler(cs, store, pt)
	mut fwd_state := &LiveForwardState{
		jobs: map[int]JobForwardState{}
	}
	mut cancel_pipe := new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}

	mut fb := &FallbackCounter{}
	mut watchdog := &substrate.KernelCoverageWatchdog{}
	mut heat := &substrate.ExpertHeatTracker{}
	mut heat_map_val := substrate.new_expert_heatmap(1, 1)
	heat_map := &heat_map_val
	mut metrics := &ServerMetrics{}
	mut tel_bus := &TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	stub_fwd := fn [mut fb, mut fwd_state] (inp scheduler.ForwardVerifyInput) !scheduler.ForwardVerifyOutput {
		fb.calls << inp.job_id
		mut st := fwd_state.jobs[inp.job_id] or { JobForwardState{} }
		st.kv_synced_len = inp.prefix.len
		// Simulate a template fast-forward chunk emitted during single-job continuation.
		mut extra := []u32{}
		if st.has_tpl {
			extra = [u32(90), 91]
			st.kv_synced_len += extra.len
		}
		fwd_state.jobs[inp.job_id] = st
		return scheduler.ForwardVerifyOutput{
			next_token:           u32(inp.job_id)
			extra_emitted_tokens: extra
		}
	}
	batch_fn := build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat, heat_map,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		stub_fwd)

	// 1. image_spans + mrope_pos_delta lane paired with normal lane MUST be excluded from bsz>=2.
	img_job := JobForwardState{
		kv_synced_len:     3
		image_spans:       [model.ImageEmbedSpan{
			start_pos:  1
			num_tokens: 4
		}]
		mrope_pos_delta:   -8
		mrope_delta_ready: true
	}
	assert !batch_lane_eligible_for_multi(&img_job)
	fwd_state.jobs[301] = img_job
	fwd_state.jobs[302] = JobForwardState{
		kv_synced_len: 3
	}
	outs_img := batch_fn([
		scheduler.ForwardVerifyInput{
			job_id:      301
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		scheduler.ForwardVerifyInput{
			job_id:      302
			gdn_slot:    1
			prefix:      [u32(5), 6, 7, 8]
			loop_passes: 1
		},
	]) or { panic('mrope exclusion batch failed: ${err.msg()}') }
	assert outs_img.len == 2
	assert fb.calls == [301, 302]
	assert outs_img[0].next_token == 301
	assert outs_img[1].next_token == 302
	assert fwd_state.batch_rope_pos_scratch.len == 0

	// 2. has_tpl lane (where deferred_ff_* is guarded behind !st.has_tpl in batch_lane_eligible_for_multi)
	// MUST route through single-job fallback across multiple continuation steps without losing FF progress.
	fb.calls.clear()
	tpl_job := JobForwardState{
		kv_synced_len: 3
		has_tpl:       true
	}
	assert !batch_lane_eligible_for_multi(&tpl_job)
	fwd_state.jobs[303] = tpl_job
	fwd_state.jobs[304] = JobForwardState{
		kv_synced_len: 3
	}
	outs_step1 := batch_fn([
		scheduler.ForwardVerifyInput{
			job_id:      303
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		scheduler.ForwardVerifyInput{
			job_id:      304
			gdn_slot:    1
			prefix:      [u32(5), 6, 7, 8]
			loop_passes: 1
		},
	]) or { panic('template step 1 failed: ${err.msg()}') }
	assert fb.calls == [303, 304]
	assert outs_step1[0].extra_emitted_tokens == [u32(90), 91]
	st303_1 := fwd_state.jobs[303] or { panic('missing job 303 after step 1') }
	st304_1 := fwd_state.jobs[304] or { panic('missing job 304 after step 1') }
	assert st303_1.kv_synced_len == 6
	assert outs_step1[1].extra_emitted_tokens.len == 0
	assert st304_1.kv_synced_len == 4

	// Step 2 continuation with updated prefixes (including FF tokens on job 303).
	fb.calls.clear()
	outs_step2 := batch_fn([
		scheduler.ForwardVerifyInput{
			job_id:      303
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4, 90, 91, 303]
			loop_passes: 1
		},
		scheduler.ForwardVerifyInput{
			job_id:      304
			gdn_slot:    1
			prefix:      [u32(5), 6, 7, 8, 304]
			loop_passes: 1
		},
	]) or { panic('template step 2 failed: ${err.msg()}') }
	assert fb.calls == [303, 304]
	assert outs_step2[0].extra_emitted_tokens == [u32(90), 91]
	st303_2 := fwd_state.jobs[303] or { panic('missing job 303 after step 2') }
	st304_2 := fwd_state.jobs[304] or { panic('missing job 304 after step 2') }
	assert st303_2.kv_synced_len == 9
	assert outs_step2[1].extra_emitted_tokens.len == 0
	assert st304_2.kv_synced_len == 5
}

fn test_batch_forward_nemochonk_prefix_hit_both_initial_restore() {
	mut mdl := &model.Qwen4ExpModel{
		active_arch: model.ArchFamilyDescriptor{
			family: .nemochonk
		}
	}
	mdl.cfg.max_batch_size = 4
	mdl.cfg.draft_mode = 'off'
	mdl.nc.dsa_kv_lens = [16, 24]

	mut pt := kv.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut store := &draft.MmapStore{}
	mut sched := scheduler.new_scheduler(cs, store, pt)
	mut fwd_state := &LiveForwardState{
		jobs: map[int]JobForwardState{}
	}
	mut cancel_pipe := new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}

	mut fb := &FallbackCounter{}
	mut watchdog := &substrate.KernelCoverageWatchdog{}
	mut heat := &substrate.ExpertHeatTracker{}
	mut heat_map_val := substrate.new_expert_heatmap(1, 1)
	heat_map := &heat_map_val
	mut metrics := &ServerMetrics{}
	mut tel_bus := &TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	stub_fwd := fn [mut fb] (inp scheduler.ForwardVerifyInput) !scheduler.ForwardVerifyOutput {
		fb.calls << inp.job_id
		return scheduler.ForwardVerifyOutput{
			next_token: u32(inp.job_id)
		}
	}
	batch_fn := build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat, heat_map,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		stub_fwd)

	// 1. Both jobs have kv_synced_len == 0 && prefill_synced_len > 0 with matching dsa_kv_lens.
	// Equal prefill_len enters coalesced bsz=2 prefill path and advances both kv_synced_len values.
	fwd_state.jobs[401] = JobForwardState{
		kv_synced_len: 0
	}
	fwd_state.jobs[402] = JobForwardState{
		kv_synced_len: 0
	}
	inps_match := [
		scheduler.ForwardVerifyInput{
			job_id:             401
			gdn_slot:           0
			prefix:             []u32{len: 20}
			is_prefill:         true
			prefill_len:        4
			prefill_synced_len: 16
			loop_passes:        1
		},
		scheduler.ForwardVerifyInput{
			job_id:             402
			gdn_slot:           1
			prefix:             []u32{len: 28}
			is_prefill:         true
			prefill_len:        4
			prefill_synced_len: 24
			loop_passes:        1
		},
	]
	outs_match := batch_fn(inps_match) or {
		panic('matching NemoChonk initial-restore bsz=2 batch failed: ${err.msg()}')
	}
	assert outs_match.len == 2
	assert fb.calls.len == 0, 'expected coalesced bsz=2 prefill path, got fallback calls: ${fb.calls}'
	st401 := fwd_state.jobs[401] or { panic('missing job 401') }
	st402 := fwd_state.jobs[402] or { panic('missing job 402') }
	// prefill_chunk_forward_len(4, false) == 3, leaving the final prompt token for decode.
	assert st401.kv_synced_len == 19
	assert st402.kv_synced_len == 27

	// 2. Both jobs have kv_synced_len == 0 && prefill_synced_len > 0, lane 0 matches, lane 1 mismatches.
	// MUST fail closed with explicit error referencing lane 1's prefix_synced_len and dsa_kv_lens.
	fwd_state.jobs[401] = JobForwardState{
		kv_synced_len: 0
	}
	fwd_state.jobs[402] = JobForwardState{
		kv_synced_len: 0
	}
	mdl.nc.dsa_kv_lens = [16, 99]
	mut got_err := ''
	_ = batch_fn(inps_match) or {
		got_err = err.msg()
		[]scheduler.ForwardVerifyOutput{}
	}
	assert got_err.contains('prefix_synced_len=24'), 'expected mismatch error for slot 1, got: "${got_err}"'
	assert got_err.contains('dsa_kv_lens'), 'expected dsa_kv_lens in mismatch error, got: "${got_err}"'
	assert fb.calls.len == 0, 'mismatch must fail closed without invoking fallback fwd'
}
