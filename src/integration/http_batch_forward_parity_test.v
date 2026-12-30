// Scope: Regression test for http_batch_forward.v parity vs http_forward_single.v.
// Targets: batch_lane_eligible_for_multi, CancelPipe gating, heterogeneous decision-only routing,
// template/mrope exclusion, and NemoChonk initial-restore prefix sync inside build_batch_forward_fn.
// Invariants: weight_edits, image_spans, has_tpl, and has_trigger_fsm lanes never enter bsz>=2 decode;
// decision-only candidate logprobs share bsz=2 safely with normal lanes without corrupting peer state;
// NemoChonk bsz>=2 initial-restore batches pass when dsa_kv_lens match and fail closed on mismatch.
module integration

import config
import contracts
import model.adapters
import model.nemochonk
import model.qwen4
import model.qwen4.infra as q4infra
import scheduler.core as sched_core
import server.http as srv_http
import server.infra
import storage
import sys.telemetry
import tokenizer
import cognition.grammar
import draft.store
import kv.core

fn test_batch_lane_eligible_for_multi_exclusions() {
	// Clean normal job passes eligibility.
	clean := srv_http.JobForwardState{}
	assert srv_http.batch_lane_eligible_for_multi(&clean)

	// Decision-only candidate logprobs still allowed in multi-lane decode.
	decision := srv_http.JobForwardState{
		want_logprobs:       true
		is_decision_only:    true
		candidate_token_ids: [u32(10), u32(20)]
	}
	assert srv_http.batch_lane_eligible_for_multi(&decision)

	// High-risk parity gaps MUST be excluded from bsz >= 2 batching.
	with_edits := srv_http.JobForwardState{
		weight_edits: [adapters.EphemeralUnitEdit{
			layer: 0
		}]
	}
	assert !srv_http.batch_lane_eligible_for_multi(&with_edits), 'weight_edits must exclude lane from batch'

	with_images := srv_http.JobForwardState{
		image_spans: [contracts.ImageEmbedSpan{
			start_pos:  1
			num_tokens: 4
		}]
	}
	assert !srv_http.batch_lane_eligible_for_multi(&with_images), 'image_spans must exclude lane from batch'

	with_trigger := srv_http.JobForwardState{
		has_trigger_fsm: true
	}
	assert !srv_http.batch_lane_eligible_for_multi(&with_trigger), 'has_trigger_fsm must exclude lane from batch'

	// Existing exclusions remain enforced.
	assert !srv_http.batch_lane_eligible_for_multi(&srv_http.JobForwardState{
		has_loopcd_omega: true
	})
	assert !srv_http.batch_lane_eligible_for_multi(&srv_http.JobForwardState{
		has_loopcd_ref: true
	})
	assert !srv_http.batch_lane_eligible_for_multi(&srv_http.JobForwardState{
		logit_bias: {
			1: f32(0.5)
		}
	})
	assert !srv_http.batch_lane_eligible_for_multi(&srv_http.JobForwardState{
		want_logprobs: true
	})
	assert !srv_http.batch_lane_eligible_for_multi(&srv_http.JobForwardState{
		prompt_logprobs_n: 1
	})
	assert !srv_http.batch_lane_eligible_for_multi(&srv_http.JobForwardState{
		has_gbnf: true
	})
	assert !srv_http.batch_lane_eligible_for_multi(&srv_http.JobForwardState{
		has_tpl: true
	})
	assert !srv_http.batch_lane_eligible_for_multi(&srv_http.JobForwardState{
		tag_gbnf_grammars: {
			'tool': grammar.GbnfGrammar{}
		}
	})
}

fn test_batch_forward_excludes_unsafe_lanes_and_skips_cancelled() {
	mut mdl := &qwen4.Qwen4ExpModel{}
	mdl.cfg.max_batch_size = 4
	mdl.cfg.draft_mode = 'off'

	mut pt := core.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut mmap_store := &store.MmapStore{}
	mut sched := sched_core.new_scheduler(cs, mmap_store, pt)
	mut fwd_state := &srv_http.LiveForwardState{
		jobs: map[int]srv_http.JobForwardState{}
	}
	mut cancel_pipe := infra.new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}

	// Register job 101 and immediately cancel it.
	ep_cancel := cancel_pipe.register_job(101)
	assert cancel_pipe.signal_cancel(101, ep_cancel)
	fwd_state.jobs[101] = srv_http.JobForwardState{
		kv_synced_len: 3
		cancel_epoch:  ep_cancel
	}
	// Job 102 is active and has weight_edits; it must be routed to single-job fwd.
	fwd_state.jobs[102] = srv_http.JobForwardState{
		kv_synced_len: 3
		weight_edits:  [adapters.EphemeralUnitEdit{
			layer: 0
		}]
	}
	// Job 103 is active and clean; with job 102 excluded, elig_orig_idx.len < 2 so it runs via fwd.
	fwd_state.jobs[103] = srv_http.JobForwardState{
		kv_synced_len: 3
	}

	mut watchdog := &telemetry.KernelCoverageWatchdog{}
	mut heat := &telemetry.ExpertHeatTracker{}
	mut heat_map_val := telemetry.new_expert_heatmap(1, 1)
	heat_map := &heat_map_val
	mut metrics := &infra.ServerMetrics{}
	mut tel_bus := &infra.TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	stub_fwd := fn (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		return sched_core.ForwardVerifyOutput{
			next_token: u32(inp.job_id)
		}
	}
	batch_fn := srv_http.build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat, heat_map,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		stub_fwd)

	inps := [
		sched_core.ForwardVerifyInput{
			job_id:      101
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
			job_id:      102
			gdn_slot:    1
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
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
	mut mdl := &qwen4.Qwen4ExpModel{}
	mdl.cfg.max_batch_size = 4
	mdl.cfg.draft_mode = 'off'

	mut pt := core.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut mmap_store := &store.MmapStore{}
	mut sched := sched_core.new_scheduler(cs, mmap_store, pt)
	mut fwd_state := &srv_http.LiveForwardState{
		jobs: map[int]srv_http.JobForwardState{}
	}
	mut cancel_pipe := infra.new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}

	mut cap_dec := &srv_http.JobCapture{}
	mut cap_norm := &srv_http.JobCapture{}
	// Lane 0: decision-only candidate logprobs lane (eligible for bsz=2).
	fwd_state.jobs[201] = srv_http.JobForwardState{
		kv_synced_len:       3
		want_logprobs:       true
		is_decision_only:    true
		candidate_token_ids: [u32(10), u32(25)]
		capture:             cap_dec
	}
	// Lane 1: normal decode lane (no logprobs, no candidates).
	fwd_state.jobs[202] = srv_http.JobForwardState{
		kv_synced_len: 5
		rng_step:      2
		capture:       cap_norm
	}

	mut fb := &FallbackCounter{}
	mut watchdog := &telemetry.KernelCoverageWatchdog{}
	mut heat := &telemetry.ExpertHeatTracker{}
	mut heat_map_val := telemetry.new_expert_heatmap(1, 1)
	heat_map := &heat_map_val
	mut metrics := &infra.ServerMetrics{}
	mut tel_bus := &infra.TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	stub_fwd := fn [mut fb] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		fb.calls << inp.job_id
		return sched_core.ForwardVerifyOutput{
			next_token: u32(inp.job_id)
		}
	}
	batch_fn := srv_http.build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat, heat_map,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		stub_fwd)

	inps := [
		sched_core.ForwardVerifyInput{
			job_id:      201
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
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
	fwd_state.jobs[203] = srv_http.JobForwardState{
		kv_synced_len: 3
		want_logprobs: true
	}
	fwd_state.jobs[204] = srv_http.JobForwardState{
		kv_synced_len: 5
	}
	inps_excl := [
		sched_core.ForwardVerifyInput{
			job_id:      203
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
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
	mut mdl := &qwen4.Qwen4ExpModel{}
	mdl.cfg.max_batch_size = 4
	mdl.cfg.draft_mode = 'off'

	mut pt := core.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut mmap_store := &store.MmapStore{}
	mut sched := sched_core.new_scheduler(cs, mmap_store, pt)
	mut fwd_state := &srv_http.LiveForwardState{
		jobs: map[int]srv_http.JobForwardState{}
	}
	mut cancel_pipe := infra.new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}

	mut fb := &FallbackCounter{}
	mut watchdog := &telemetry.KernelCoverageWatchdog{}
	mut heat := &telemetry.ExpertHeatTracker{}
	mut heat_map_val := telemetry.new_expert_heatmap(1, 1)
	heat_map := &heat_map_val
	mut metrics := &infra.ServerMetrics{}
	mut tel_bus := &infra.TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	stub_fwd := fn [mut fb, mut fwd_state] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		fb.calls << inp.job_id
		mut st := fwd_state.jobs[inp.job_id] or { srv_http.JobForwardState{} }
		st.kv_synced_len = inp.prefix.len
		// Simulate a template fast-forward chunk emitted during single-job continuation.
		mut extra := []u32{}
		if st.has_tpl {
			extra = [u32(90), 91]
			st.kv_synced_len += extra.len
		}
		fwd_state.jobs[inp.job_id] = st
		return sched_core.ForwardVerifyOutput{
			next_token:           u32(inp.job_id)
			extra_emitted_tokens: extra
		}
	}
	batch_fn := srv_http.build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat, heat_map,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		stub_fwd)

	// 1. image_spans + mrope_pos_delta lane paired with normal lane MUST be excluded from bsz>=2.
	img_job := srv_http.JobForwardState{
		kv_synced_len:     3
		image_spans:       [contracts.ImageEmbedSpan{
			start_pos:  1
			num_tokens: 4
		}]
		mrope_pos_delta:   -8
		mrope_delta_ready: true
	}
	assert !srv_http.batch_lane_eligible_for_multi(&img_job)
	fwd_state.jobs[301] = img_job
	fwd_state.jobs[302] = srv_http.JobForwardState{
		kv_synced_len: 3
	}
	outs_img := batch_fn([
		sched_core.ForwardVerifyInput{
			job_id:      301
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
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
	tpl_job := srv_http.JobForwardState{
		kv_synced_len: 3
		has_tpl:       true
	}
	assert !srv_http.batch_lane_eligible_for_multi(&tpl_job)
	fwd_state.jobs[303] = tpl_job
	fwd_state.jobs[304] = srv_http.JobForwardState{
		kv_synced_len: 3
	}
	outs_step1 := batch_fn([
		sched_core.ForwardVerifyInput{
			job_id:      303
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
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
		sched_core.ForwardVerifyInput{
			job_id:      303
			gdn_slot:    0
			prefix:      [u32(1), 2, 3, 4, 90, 91, 303]
			loop_passes: 1
		},
		sched_core.ForwardVerifyInput{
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
	mut mdl := &qwen4.Qwen4ExpModel{
		active_arch: q4infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		nc_engine:   &nemochonk.NemoChonkEngine{}
	}
	mdl.cfg.max_batch_size = 4
	mdl.cfg.draft_mode = 'off'
	mdl.nc_engine.nc.dsa.dsa_kv_lens = [16, 24]

	mut pt := core.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut mmap_store := &store.MmapStore{}
	mut sched := sched_core.new_scheduler(cs, mmap_store, pt)
	mut fwd_state := &srv_http.LiveForwardState{
		jobs: map[int]srv_http.JobForwardState{}
	}
	mut cancel_pipe := infra.new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}

	mut fb := &FallbackCounter{}
	mut watchdog := &telemetry.KernelCoverageWatchdog{}
	mut heat := &telemetry.ExpertHeatTracker{}
	mut heat_map_val := telemetry.new_expert_heatmap(1, 1)
	heat_map := &heat_map_val
	mut metrics := &infra.ServerMetrics{}
	mut tel_bus := &infra.TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	stub_fwd := fn [mut fb] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		fb.calls << inp.job_id
		return sched_core.ForwardVerifyOutput{
			next_token: u32(inp.job_id)
		}
	}
	batch_fn := srv_http.build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat, heat_map,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		stub_fwd)

	// 1. Both jobs have kv_synced_len == 0 && prefill_synced_len > 0 with matching dsa_kv_lens.
	// Equal prefill_len enters coalesced bsz=2 prefill path and advances both kv_synced_len values.
	fwd_state.jobs[401] = srv_http.JobForwardState{
		kv_synced_len: 0
	}
	fwd_state.jobs[402] = srv_http.JobForwardState{
		kv_synced_len: 0
	}
	inps_match := [
		sched_core.ForwardVerifyInput{
			job_id:             401
			gdn_slot:           0
			prefix:             []u32{len: 20}
			is_prefill:         true
			prefill_len:        4
			prefill_synced_len: 16
			loop_passes:        1
		},
		sched_core.ForwardVerifyInput{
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
	fwd_state.jobs[401] = srv_http.JobForwardState{
		kv_synced_len: 0
	}
	fwd_state.jobs[402] = srv_http.JobForwardState{
		kv_synced_len: 0
	}
	mdl.nc_engine.nc.dsa.dsa_kv_lens = [16, 99]
	mut got_err := ''
	_ = batch_fn(inps_match) or {
		got_err = err.msg()
		[]sched_core.ForwardVerifyOutput{}
	}
	assert got_err.contains('prefix_synced_len=24'), 'expected mismatch error for slot 1, got: "${got_err}"'
	assert got_err.contains('dsa_kv_lens'), 'expected dsa_kv_lens in mismatch error, got: "${got_err}"'
	assert fb.calls.len == 0, 'mismatch must fail closed without invoking fallback fwd'
}

// Verifies dry-run batch routing, zero fallback, per-lane metadata progression, and
// decision-only candidate slice isolation across needle_pos in 0..bsz-1 for bsz=2,4,8
// vs solo bsz=1 (empty Qwen4ExpModel{} does not execute real weights; numerical logit
// parity is verified by the -d cuda GPU suites).
fn test_batch_forward_needle_position_routing_and_state_invariance() {
	mut mdl := &qwen4.Qwen4ExpModel{}
	mdl.cfg.max_batch_size = 8
	mdl.cfg.draft_mode = 'off'

	mut pt := core.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut mmap_store := &store.MmapStore{}
	mut sched := sched_core.new_scheduler(cs, mmap_store, pt)
	mut fwd_state := &srv_http.LiveForwardState{
		jobs: map[int]srv_http.JobForwardState{}
	}
	mut cancel_pipe := infra.new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}

	mut fb := &FallbackCounter{}
	mut watchdog := &telemetry.KernelCoverageWatchdog{}
	mut heat := &telemetry.ExpertHeatTracker{}
	mut heat_map_val := telemetry.new_expert_heatmap(1, 1)
	heat_map := &heat_map_val
	mut metrics := &infra.ServerMetrics{}
	mut tel_bus := &infra.TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	// Empty Qwen4ExpModel{} emits token 0 and 3 zero candidate logits; stub_fwd mirrors solo state progression.
	stub_fwd := fn [mut fb, mut fwd_state] (inp sched_core.ForwardVerifyInput) !sched_core.ForwardVerifyOutput {
		fb.calls << inp.job_id
		mut st := fwd_state.jobs[inp.job_id] or { srv_http.JobForwardState{} }
		st.kv_synced_len = inp.prefix.len
		st.decoded_tokens++
		st.rng_step++
		if st.candidate_token_ids.len > 0 {
			st.candidate_logits = []f32{len: st.candidate_token_ids.len, init: f32(0.0)}
			if st.capture != unsafe { nil } {
				st.capture.candidate_logits = st.candidate_logits.clone()
			}
		}
		fwd_state.jobs[inp.job_id] = st
		return sched_core.ForwardVerifyOutput{
			next_token: u32(0)
		}
	}
	batch_fn := srv_http.build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat, heat_map,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		stub_fwd)

	needle_prompt := [u32(42), 77, 13, 99, 251]
	needle_id := 900
	fwd_state.jobs[needle_id] = srv_http.JobForwardState{
		kv_synced_len:       needle_prompt.len - 1
		rng_step:            3
		want_logprobs:       true
		is_decision_only:    true
		candidate_token_ids: [u32(10), u32(25), u32(42)]
		capture:             &srv_http.JobCapture{}
	}
	ref_out := batch_fn([
		sched_core.ForwardVerifyInput{
			job_id:      needle_id
			gdn_slot:    0
			prefix:      needle_prompt
			loop_passes: 1
		},
	]) or { panic('solo needle batch_fn failed: ${err.msg()}') }
	assert ref_out.len == 1
	ref_st := fwd_state.jobs[needle_id] or { panic('missing solo needle state') }

	for bsz in [2, 4, 8] {
		for needle_pos in 0 .. bsz {
			fb.calls.clear()
			fwd_state.jobs.clear()
			mut inps := []sched_core.ForwardVerifyInput{cap: bsz}
			mut cap_needle := &srv_http.JobCapture{}
			for i in 0 .. bsz {
				if i == needle_pos {
					fwd_state.jobs[needle_id] = srv_http.JobForwardState{
						kv_synced_len:       needle_prompt.len - 1
						rng_step:            3
						want_logprobs:       true
						is_decision_only:    true
						candidate_token_ids: [u32(10), u32(25), u32(42)]
						capture:             cap_needle
					}
					inps << sched_core.ForwardVerifyInput{
						job_id:      needle_id
						gdn_slot:    i
						prefix:      needle_prompt
						loop_passes: 1
					}
				} else {
					fid := 1000 + bsz * 10 + i
					filler_len := 2 + (i % 5)
					mut filler := []u32{len: filler_len}
					for k in 0 .. filler_len {
						filler[k] = u32(500 + i * 17 + k)
					}
					fwd_state.jobs[fid] = srv_http.JobForwardState{
						kv_synced_len: filler_len - 1
						rng_step:      i
						capture:       &srv_http.JobCapture{}
					}
					inps << sched_core.ForwardVerifyInput{
						job_id:      fid
						gdn_slot:    i
						prefix:      filler
						loop_passes: 1
					}
				}
			}
			outs := batch_fn(inps) or {
				panic('bsz=${bsz} needle_pos=${needle_pos} failed: ${err.msg()}')
			}
			assert outs.len == bsz
			assert fb.calls.len == 0, 'bsz=${bsz} needle_pos=${needle_pos} unexpectedly fell back: ${fb.calls}'
			got_out := outs[needle_pos]
			assert got_out.next_token == ref_out[0].next_token, 'bsz=${bsz} needle_pos=${needle_pos} token mismatch: got=${got_out.next_token} want=${ref_out[0].next_token}'
			assert got_out.finished == ref_out[0].finished
			got_st := fwd_state.jobs[needle_id] or { panic('missing needle state') }
			assert got_st.kv_synced_len == ref_st.kv_synced_len
			assert got_st.decoded_tokens == ref_st.decoded_tokens
			assert got_st.rng_step == ref_st.rng_step
			assert ref_st.candidate_logits.len == 3, 'expected 3 candidate logits, got ${ref_st.candidate_logits.len}'
			assert got_st.candidate_logits.len == 3
			assert cap_needle.candidate_logits.len == 3
			for i in 0 .. bsz {
				if i == needle_pos {
					continue
				}
				fid := 1000 + bsz * 10 + i
				fst := fwd_state.jobs[fid] or { panic('missing filler state ${fid}') }
				assert fst.candidate_logits.len == 0, 'bsz=${bsz} needle_pos=${needle_pos} filler ${fid} leaked candidate_logits'
			}
		}
	}
}
