// Scope: Regression test for NemoChonk batch prefill/decode prefix_synced_len validation.
// Targets: check_nemochonk_prefill_sync and build_batch_forward_fn concurrent job transitions.
// Invariants: Fail closed on initial restore mismatch (kv_synced_len == 0); never falsely fault after kv_synced_len advances past prefill_synced_len.
module integration

import config
import draft.store
import kv.core
import model.nemochonk
import model.qwen4
import model.qwen4.infra as q4infra
import scheduler.core as sched_core
import server.http as srv_http
import server.infra
import storage
import sys.telemetry
import tokenizer

fn test_check_nemochonk_prefill_sync_bounds_and_match() {
	mut mdl := &qwen4.Qwen4ExpModel{
		active_arch: q4infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		nc_engine:   &nemochonk.NemoChonkEngine{}
	}
	mdl.nc_engine.nc.dsa.dsa_kv_lens = [67584, 40448]

	// Matching initial restore passes.
	srv_http.check_nemochonk_prefill_sync(mdl, &sched_core.ForwardVerifyInput{
		gdn_slot:           0
		prefill_synced_len: 67584
	}) or { panic('expected matching dsa_kv_lens to pass, got: ${err.msg()}') }

	// Mismatched dsa_kv_lens fails closed.
	mut mismatch_failed := false
	srv_http.check_nemochonk_prefill_sync(mdl, &sched_core.ForwardVerifyInput{
		gdn_slot:           0
		prefill_synced_len: 67584
	}) or { mismatch_failed = true }
	assert !mismatch_failed

	mdl.nc_engine.nc.dsa.dsa_kv_lens[0] = 0
	srv_http.check_nemochonk_prefill_sync(mdl, &sched_core.ForwardVerifyInput{
		gdn_slot:           0
		prefill_synced_len: 67584
	}) or { mismatch_failed = true }
	assert mismatch_failed, 'mismatched dsa_kv_lens must fail closed'

	// Out-of-bounds slots fail closed.
	mut neg_slot_failed := false
	srv_http.check_nemochonk_prefill_sync(mdl, &sched_core.ForwardVerifyInput{
		gdn_slot:           -1
		prefill_synced_len: 67584
	}) or { neg_slot_failed = true }
	assert neg_slot_failed, 'negative gdn_slot must fail closed'

	mut oob_slot_failed := false
	srv_http.check_nemochonk_prefill_sync(mdl, &sched_core.ForwardVerifyInput{
		gdn_slot:           2
		prefill_synced_len: 67584
	}) or { oob_slot_failed = true }
	assert oob_slot_failed, 'out-of-range gdn_slot must fail closed'
}

fn test_batch_forward_allows_advanced_kv_synced_len_and_catches_initial_mismatch() {
	mut mdl := &qwen4.Qwen4ExpModel{
		active_arch: q4infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		nc_engine:   &nemochonk.NemoChonkEngine{}
	}
	mdl.cfg.max_batch_size = 4
	mdl.cfg.draft_mode = 'off'
	mdl.nc_engine.nc.dsa.dsa_kv_lens = [67840, 40704]

	mut pt := core.new_page_table(64, 256, false, true)
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut mmap_store := &store.MmapStore{}
	mut sched := sched_core.new_scheduler(cs, mmap_store, pt)
	mut fwd_state := &srv_http.LiveForwardState{
		jobs: map[int]srv_http.JobForwardState{}
	}
	// Both concurrent jobs already advanced past their initial restored prefix_synced_len.
	fwd_state.jobs[38] = srv_http.JobForwardState{
		kv_synced_len: 67840
	}
	fwd_state.jobs[39] = srv_http.JobForwardState{
		kv_synced_len: 40704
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
	cancel_pipe := infra.new_cancel_pipe()
	defer {
		cancel_pipe.close()
	}
	batch_fn := srv_http.build_batch_forward_fn(mdl, mut pt, &sched, fwd_state, watchdog, heat, heat_map,
		metrics, tel_bus, disk_ref, cancel_pipe, cs, true, []u32{}, ?&tokenizer.BpeTokenizer(none),
		stub_fwd)

	// 1. Concurrent prefill pair after initial restore advanced dsa_kv_lens past prefill_synced_len.
	// Using mismatched prefill_len forces the non-coalesced fallback path cleanly in dry mode.
	inps_advanced := [
		sched_core.ForwardVerifyInput{
			job_id:             38
			gdn_slot:           0
			prefix:             []u32{len: 100}
			is_prefill:         true
			prefill_len:        32
			prefill_synced_len: 67584
			loop_passes:        1
		},
		sched_core.ForwardVerifyInput{
			job_id:             39
			gdn_slot:           1
			prefix:             []u32{len: 100}
			is_prefill:         true
			prefill_len:        16
			prefill_synced_len: 40448
			loop_passes:        1
		},
	]
	outs := batch_fn(inps_advanced) or {
		panic('batch_fn falsely faulted after kv_synced_len advanced past prefill_synced_len: ${err.msg()}')
	}
	assert outs.len == 2
	assert outs[0].next_token == 38
	assert outs[1].next_token == 39

	// 2. Initial restore mismatch (kv_synced_len == 0 && dsa_kv_lens != prefill_synced_len) MUST still fail closed.
	fwd_state.jobs[51] = srv_http.JobForwardState{
		kv_synced_len: 0
	}
	mdl.nc_engine.nc.dsa.dsa_kv_lens[0] = 0
	inps_initial_mismatch := [
		sched_core.ForwardVerifyInput{
			job_id:             51
			gdn_slot:           0
			prefix:             []u32{len: 67600}
			is_prefill:         true
			prefill_len:        16
			prefill_synced_len: 67584
			loop_passes:        1
		},
		sched_core.ForwardVerifyInput{
			job_id:             52
			gdn_slot:           1
			prefix:             []u32{len: 40500}
			is_prefill:         true
			prefill_len:        32
			prefill_synced_len: 40448
			loop_passes:        1
		},
	]
	mut got_err := ''
	_ = batch_fn(inps_initial_mismatch) or {
		got_err = err.msg()
		[]sched_core.ForwardVerifyOutput{}
	}
	assert got_err.contains('prefix_synced_len=67584'), 'expected initial restore mismatch error, got: "${got_err}"'
}
