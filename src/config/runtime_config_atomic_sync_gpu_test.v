// Scope: CUDA-side hot-atomic knob synchronization for RuntimeConfig updates under -d cuda.
// Targets: cuda.sync_atomic_knobs through ConfigStore.update_knobs for prefill fp4, ballot verify, nvfp4_4over6,
//          MoE LDA, and deterministic mode; failed-update atomicity.
// Invariants: Each successful hot-knob update makes the live es_get_* C atomics match the new snapshot;
//             a rejected update leaves both the snapshot and every live CUDA atomic untouched.
module config

import cuda

fn test_hot_cuda_atomics_follow_config_updates_and_reject_atomically() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'

	orig_prefill := cuda.get_prefill_nvfp4_enabled()
	orig_ballot := cuda.get_moe_ballot_verify_enabled()
	orig_446 := cuda.get_nvfp4_4over6_enabled()
	orig_lda := cuda.get_moe_lda_enabled()
	orig_det := cuda.get_deterministic_mode()
	defer {
		cuda.set_prefill_nvfp4_enabled(orig_prefill)
		cuda.set_moe_ballot_verify_enabled(orig_ballot)
		cuda.set_nvfp4_4over6_enabled(orig_446)
		cuda.set_moe_lda_enabled(orig_lda)
		cuda.set_deterministic_mode(orig_det)
	}

	mut store := new_config_store(RuntimeConfig{})
	store.set_apply_hook(fn (cfg &RuntimeConfig) {
		cuda.sync_atomic_knobs(cfg.cuda_atomic_knobs())
	})
	// Toggle every live atomic away from its default in one transaction.
	ep1 := store.update_knobs({
		'prefill_nvfp4_enabled':     'false'
		'moe_ballot_verify_enabled': 'true'
		'nvfp4_4over6_enabled':      'false'
		'moe_lda_enabled':           'false'
		'deterministic':             'true'
	}) or { panic('valid atomic knob update failed: ${err}') }
	assert ep1 == 1
	assert cuda.get_prefill_nvfp4_enabled() == 0
	assert cuda.get_moe_ballot_verify_enabled() == 1
	assert cuda.get_nvfp4_4over6_enabled() == 0
	assert cuda.get_moe_lda_enabled() == 0
	assert cuda.get_deterministic_mode() == true

	// Toggle every live atomic to the opposite state and confirm both directions.
	ep2 := store.update_knobs({
		'prefill_nvfp4_enabled':     'true'
		'moe_ballot_verify_enabled': 'false'
		'nvfp4_4over6_enabled':      'true'
		'moe_lda_enabled':           'true'
		'deterministic':             'false'
	}) or { panic('restore atomic knob update failed: ${err}') }
	assert ep2 == 2
	assert cuda.get_prefill_nvfp4_enabled() == 1
	assert cuda.get_moe_ballot_verify_enabled() == 0
	assert cuda.get_nvfp4_4over6_enabled() == 1
	assert cuda.get_moe_lda_enabled() == 1
	assert cuda.get_deterministic_mode() == false

	// Failed update must not partially apply or sync any CUDA atomic.
	mut failed := false
	store.update_knobs({
		'prefill_nvfp4_enabled':     'false'
		'moe_ballot_verify_enabled': 'true'
		'moe_conf_thresh':           'not-a-float'
	}) or {
		failed = true
		u64(0)
	}
	assert failed
	assert store.snapshot().epoch == ep2
	assert store.snapshot().prefill_nvfp4_enabled
	assert !store.snapshot().moe_ballot_verify_enabled
	assert cuda.get_prefill_nvfp4_enabled() == 1
	assert cuda.get_moe_ballot_verify_enabled() == 0
	assert cuda.get_nvfp4_4over6_enabled() == 1
	assert cuda.get_moe_lda_enabled() == 1
	assert cuda.get_deterministic_mode() == false
}
