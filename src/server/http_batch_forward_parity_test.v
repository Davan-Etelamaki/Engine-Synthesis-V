// Scope: Regression test for http_batch_forward.v parity vs http_forward_single.v.
// Targets: batch_lane_eligible_for_multi and CancelPipe gating inside build_batch_forward_fn.
// Invariants: weight_edits, image_spans, and has_trigger_fsm lanes never enter bsz>=2 decode;
// cancelled jobs return finished=true without invoking forward_step or single-job fallback.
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
	mut metrics := &ServerMetrics{}
	mut tel_bus := &TelemetrySnapshotBus{}
	disk_ref := &storage.DiskTier(unsafe { nil })
	stub_fwd := fn (inp scheduler.ForwardVerifyInput) !scheduler.ForwardVerifyOutput {
		return scheduler.ForwardVerifyOutput{
			next_token: u32(inp.job_id)
		}
	}
	batch_fn := build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?tokenizer.BpeTokenizer(none),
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
