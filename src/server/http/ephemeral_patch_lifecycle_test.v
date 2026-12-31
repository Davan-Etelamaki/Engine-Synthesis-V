// Scope: EphemeralWeightPatch cleanup, CUDA-graph exclusion, multi-step continuity, and alarm_logged cap lifecycle.
// Targets: EphemeralWeightPatch.clear, build_single_forward_fn, single_step_can_use_cuda_graph, mark_alarm_code_logged.
// Invariants: clear() resets active/layers/last_job_id; build_single_forward_fn populates and caches patches across same-job decode steps, clears on error/cancel/non-edit job, and disables CUDA graphs whenever edits/patches are active; alarm_logged stays <= 256 with a one-shot cap warning.
module http

import config
import contracts
import draft.store as draft_store
import kv.core as kv_core
import model.adapters
import model.qwen4.infra as q4infra
import scheduler
import server.admin
import server.infra
import sys.telemetry
import tokenizer

fn test_ephemeral_weight_patch_cleared_on_clear_and_forward_exit() {
	edits := [
		contracts.EphemeralUnitEdit{
			layer:          1
			unit:           3
			scale_gate:     1.25
			mix_up_to_gate: 0.1
			scale_down:     0.9
		},
	]

	// 1. Direct clear() resets active, layers, total_edits, and last_job_id so same job_id can re-apply.
	mut patch := adapters.EphemeralWeightPatch{}
	patch.set_edits_for_job(42, edits)
	assert patch.active
	assert patch.last_job_id == 42
	assert patch.total_edits() == 1
	patch.clear()
	assert !patch.active
	assert patch.last_job_id == 0
	assert patch.layers.len == 0
	assert patch.total_edits() == 0
	patch.set_edits_for_job(42, edits)
	assert patch.active
	assert patch.last_job_id == 42

	// 2. CUDA graph exclusion helper returns false whenever patch is active or request has weight_edits.
	assert single_step_can_use_cuda_graph(4, false, false, 0, false, 0)
	assert !single_step_can_use_cuda_graph(4, false, false, 0, true, 0)
	assert !single_step_can_use_cuda_graph(4, false, false, 0, false, 1)
	assert !single_step_can_use_cuda_graph(4, false, false, 0, true, 1)
	assert !single_step_can_use_cuda_graph(4, true, false, 0, false, 0)
	assert !single_step_can_use_cuda_graph(4, false, true, 0, false, 0)
	assert !single_step_can_use_cuda_graph(0, false, false, 0, false, 0)

	// 3. Dry-run non-nemochonk forward proves set_edits_for_job populates & caches patch across prefill+decode,
	//    then clears immediately on cancel and on non-edit job entry.
	mut dry_mdl := &scheduler.Qwen4ExpModel{}
	mut pt := kv_core.new_page_table(4, 16, false, false)
	mut mmap_store := &draft_store.MmapStore{}
	cs := config.new_config_store(config.RuntimeConfig{
		contexts:       4
		max_batch_size: 4
		page_size:      16
	})
	mut sched := scheduler.new_scheduler(cs, mmap_store, &pt)
	mut fwd_state := &LiveForwardState{
		jobs: map[int]JobForwardState{}
	}
	mut metrics := &infra.ServerMetrics{}
	mut watchdog := &telemetry.KernelCoverageWatchdog{}
	mut heat := &telemetry.ExpertHeatTracker{}
	mut heatmap := &telemetry.ExpertHeatmap{}
	mut admin_st := &admin.AdminHandler{}
	mut cancel_pipe := infra.new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}
	dry_fwd := build_single_forward_fn(dry_mdl, mut pt, &sched, fwd_state, metrics, watchdog, heat,
		heatmap, admin_st, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		[]string{}, u64(0), scheduler.TokenizerPrefixTree{})

	// 3a. Prefill step populates ephemeral_patch (non-vacuous) and keeps it cached for decode.
	fwd_state.jobs[201] = JobForwardState{
		weight_edits: edits
	}
	_ = dry_fwd(scheduler.ForwardVerifyInput{
		job_id:           201
		gdn_slot:         0
		prefix:           [u32(1), u32(2)]
		is_prefill:       true
		prefill_has_more: true
	}) or { panic('dry prefill with weight_edits failed: ${err}') }
	assert dry_mdl.ephemeral_patch.active
	assert dry_mdl.ephemeral_patch.last_job_id == 201
	assert dry_mdl.ephemeral_patch.total_edits() == 1

	// 3b. Consecutive decode step for the same job_id keeps patch cached (stop_hit=false).
	mut st201 := fwd_state.jobs[201] or { JobForwardState{} }
	st201.kv_synced_len = 1
	fwd_state.jobs[201] = st201
	dec_out := dry_fwd(scheduler.ForwardVerifyInput{
		job_id:     201
		gdn_slot:   0
		prefix:     [u32(1), u32(2)]
		is_prefill: false
	}) or { panic('dry decode with weight_edits failed: ${err}') }
	assert !dec_out.finished
	assert dry_mdl.ephemeral_patch.active
	assert dry_mdl.ephemeral_patch.last_job_id == 201
	assert dry_mdl.ephemeral_patch.total_edits() == 1

	// 3c. Cancelled job clears cached patch via defer registered before cancel check.
	ep := cancel_pipe.register_job(201)
	assert cancel_pipe.signal_cancel(201, ep)
	st201_c := JobForwardState{
		cancel_epoch: ep
		weight_edits: edits
	}
	fwd_state.jobs[201] = st201_c
	canc_out := dry_fwd(scheduler.ForwardVerifyInput{
		job_id:     201
		gdn_slot:   0
		prefix:     [u32(1), u32(2)]
		is_prefill: false
	}) or { panic('cancelled forward failed: ${err}') }
	assert canc_out.cancelled
	assert !dry_mdl.ephemeral_patch.active
	assert dry_mdl.ephemeral_patch.last_job_id == 0
	assert dry_mdl.ephemeral_patch.layers.len == 0

	// 3d. Non-edit job entry clears any pre-existing active patch even on early return.
	dry_mdl.ephemeral_patch.set_edits_for_job(999, edits)
	assert dry_mdl.ephemeral_patch.active
	fwd_state.jobs[202] = JobForwardState{}
	_ = dry_fwd(scheduler.ForwardVerifyInput{
		job_id:           202
		gdn_slot:         0
		prefix:           []u32{}
		is_prefill:       true
		prefill_has_more: true
	}) or { panic('expected early prefill return to succeed: ${err}') }
	assert !dry_mdl.ephemeral_patch.active
	assert dry_mdl.ephemeral_patch.last_job_id == 0
	assert dry_mdl.ephemeral_patch.layers.len == 0

	// 3e. Terminal stop_hit (fwd_step_finished == true) clears active patch on normal return.
	stop_fwd := build_single_forward_fn(dry_mdl, mut pt, &sched, fwd_state, metrics, watchdog,
		heat, heatmap, admin_st, cancel_pipe, cs, true, [u32(0)], ?&tokenizer.BpeTokenizer(none),
		[]string{}, u64(0), scheduler.TokenizerPrefixTree{})
	fwd_state.jobs[203] = JobForwardState{
		kv_synced_len: 1
		weight_edits:  edits
	}
	stop_out := stop_fwd(scheduler.ForwardVerifyInput{
		job_id:     203
		gdn_slot:   0
		prefix:     [u32(1), u32(2)]
		is_prefill: false
	}) or { panic('dry stop decode failed: ${err}') }
	assert stop_out.finished
	assert !dry_mdl.ephemeral_patch.active
	assert dry_mdl.ephemeral_patch.last_job_id == 0
	assert dry_mdl.ephemeral_patch.layers.len == 0

	// 3f. gbnf_completed early return clears lingering patch.
	dry_mdl.ephemeral_patch.set_edits_for_job(204, edits)
	assert dry_mdl.ephemeral_patch.active
	fwd_state.jobs[204] = JobForwardState{
		gbnf_completed: true
	}
	gbnf_out := dry_fwd(scheduler.ForwardVerifyInput{
		job_id:     204
		gdn_slot:   0
		prefix:     [u32(1), u32(2)]
		is_prefill: false
	}) or { panic('gbnf_completed forward failed: ${err}') }
	assert gbnf_out.finished
	assert !dry_mdl.ephemeral_patch.active
	assert dry_mdl.ephemeral_patch.last_job_id == 0
	assert dry_mdl.ephemeral_patch.layers.len == 0

	// 3g. Mixed-batch handover: unfinished edit Job A leaves patch active, then build_batch_forward_fn
	//     for unrelated non-edit Jobs B & C clears ephemeral_patch before batched forward_step.
	fwd_state.jobs[205] = JobForwardState{
		weight_edits: edits
	}
	_ = dry_fwd(scheduler.ForwardVerifyInput{
		job_id:           205
		gdn_slot:         0
		prefix:           [u32(1), u32(2)]
		is_prefill:       true
		prefill_has_more: true
	}) or { panic('dry prefill for job 205 failed: ${err}') }
	assert dry_mdl.ephemeral_patch.active
	assert dry_mdl.ephemeral_patch.last_job_id == 205
	mut tel_bus := infra.new_telemetry_snapshot_bus()
	mut disk_nil := &scheduler.DiskTier(unsafe { nil })
	batch_fwd := build_batch_forward_fn(dry_mdl, mut pt, &sched, fwd_state, watchdog, heat, heatmap,
		metrics, tel_bus, disk_nil, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		dry_fwd)
	fwd_state.jobs[301] = JobForwardState{
		kv_synced_len: 1
	}
	fwd_state.jobs[302] = JobForwardState{
		kv_synced_len: 1
	}
	batch_outs := batch_fwd([
		scheduler.ForwardVerifyInput{
			job_id:     301
			gdn_slot:   1
			prefix:     [u32(3), u32(4)]
			is_prefill: false
		},
		scheduler.ForwardVerifyInput{
			job_id:     302
			gdn_slot:   2
			prefix:     [u32(5), u32(6)]
			is_prefill: false
		},
	]) or { panic('batch forward for non-edit jobs B & C failed: ${err}') }
	assert batch_outs.len == 2
	assert !dry_mdl.ephemeral_patch.active
	assert dry_mdl.ephemeral_patch.last_job_id == 0
	assert dry_mdl.ephemeral_patch.layers.len == 0

	// 4. Error paths on nemochonk (nil nc_engine) clear patch immediately on both prefill and decode.
	mut mdl := &scheduler.Qwen4ExpModel{
		active_arch: q4infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
	}
	fwd := build_single_forward_fn(mdl, mut pt, &sched, fwd_state, metrics, watchdog, heat,
		heatmap, admin_st, cancel_pipe, cs, false, []u32{}, ?&tokenizer.BpeTokenizer(none),
		[]string{}, u64(0), scheduler.TokenizerPrefixTree{})
	fwd_state.jobs[101] = JobForwardState{
		weight_edits: edits
	}
	mut pre_errored := false
	_ = fwd(scheduler.ForwardVerifyInput{
		job_id:     101
		gdn_slot:   0
		prefix:     [u32(1), u32(2)]
		is_prefill: true
	}) or {
		pre_errored = true
		scheduler.ForwardVerifyOutput{}
	}
	assert pre_errored
	assert !mdl.ephemeral_patch.active
	assert mdl.ephemeral_patch.last_job_id == 0
	assert mdl.ephemeral_patch.layers.len == 0

	fwd_state.jobs[102] = JobForwardState{
		kv_synced_len: 1
		weight_edits:  edits
	}
	mut dec_errored := false
	_ = fwd(scheduler.ForwardVerifyInput{
		job_id:     102
		gdn_slot:   0
		prefix:     [u32(1)]
		is_prefill: false
	}) or {
		dec_errored = true
		scheduler.ForwardVerifyOutput{}
	}
	assert dec_errored
	assert !mdl.ephemeral_patch.active
	assert mdl.ephemeral_patch.last_job_id == 0
	assert mdl.ephemeral_patch.layers.len == 0
}

fn test_alarm_logged_cap_and_oneshot_warning() {
	mut metrics := &infra.ServerMetrics{
		alarm_logged: map[string]bool{}
	}
	mut cap_state := &AlarmLoggedCapState{}

	// First unseen returns true; repeat returns false.
	assert mark_alarm_code_logged(mut metrics, 'alarm_0', mut cap_state)
	assert !mark_alarm_code_logged(mut metrics, 'alarm_0', mut cap_state)
	assert metrics.alarm_logged.len == 1
	assert !cap_state.warned

	// Fill to exactly 256 distinct alarm codes; cap warning has not fired yet.
	for i := 1; i < max_alarm_logged_codes; i++ {
		assert mark_alarm_code_logged(mut metrics, 'alarm_${i}', mut cap_state)
	}
	assert metrics.alarm_logged.len == max_alarm_logged_codes
	assert !cap_state.warned

	// 257th unseen code returns false, does not grow map, and triggers one-shot warning.
	assert !mark_alarm_code_logged(mut metrics, 'alarm_overflow_1', mut cap_state)
	assert metrics.alarm_logged.len == max_alarm_logged_codes
	assert cap_state.warned

	// Already-logged code at cap still returns false; additional unseen code stays rejected.
	assert !mark_alarm_code_logged(mut metrics, 'alarm_0', mut cap_state)
	assert !mark_alarm_code_logged(mut metrics, 'alarm_overflow_2', mut cap_state)
	assert metrics.alarm_logged.len == max_alarm_logged_codes
	assert cap_state.warned
}

fn test_empty_vocab_strs_skips_template_mask_and_preserves_draft_acceptance() {
	mut dry_mdl := &scheduler.Qwen4ExpModel{}
	mut pt := kv_core.new_page_table(4, 16, false, false)
	mut mmap_store := &draft_store.MmapStore{}
	cs := config.new_config_store(config.RuntimeConfig{
		contexts:               4
		max_batch_size:         4
		page_size:              16
		xgrammar_cache_enabled: false
	})
	mut sched := scheduler.new_scheduler(cs, mmap_store, &pt)
	mut fwd_state := &LiveForwardState{
		jobs: map[int]JobForwardState{}
	}
	mut metrics := &infra.ServerMetrics{}
	mut watchdog := &telemetry.KernelCoverageWatchdog{}
	mut heat := &telemetry.ExpertHeatTracker{}
	mut heatmap := &telemetry.ExpertHeatmap{}
	mut admin_st := &admin.AdminHandler{}
	mut cancel_pipe := infra.new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}
	// Non-empty trie paired with empty vocab_strs: kills `vocab_strs.len > 0` -> `>= 0`
	// at http_forward_single.v:191 (mutant compiles non-empty active_mask and zeroes drafts).
	trie := scheduler.new_tokenizer_prefix_tree(['}', '{'])
	assert trie.nodes.len > 0
	dry_fwd := build_single_forward_fn(dry_mdl, mut pt, &sched, fwd_state, metrics, watchdog, heat,
		heatmap, admin_st, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		[]string{}, u64(0), trie)
	fwd_state.jobs[401] = JobForwardState{
		kv_synced_len: 1
		has_tpl:       true
		tpl_ctrl:      scheduler.DynamicTemplateController{
			active:             false
			auto_activate_name: 'tool'
			in_think:           false
		}
	}
	// Dry-run Qwen4ExpModel emits token 0 on every verify row.
	out := dry_fwd(scheduler.ForwardVerifyInput{
		job_id:       401
		gdn_slot:     0
		prefix:       [u32(1), u32(2)]
		draft_tokens: [u32(0), u32(0)]
		is_prefill:   false
	}) or { panic('dry template decode failed: ${err}') }
	assert !out.finished
	assert out.accepted_count == 2, 'expected 2 accepted drafts with empty vocab_strs, got ${out.accepted_count}'
}
