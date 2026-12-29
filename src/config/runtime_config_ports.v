module config

import contracts

// ConfigApplyHook runs after update_knobs commits while ConfigStore.mu is held
// to preserve epoch-ordered application; callbacks MUST be non-reentrant and
// must never call ConfigStore methods (snapshot, update_knobs, set_*).
pub type ConfigApplyHook = fn (cfg &RuntimeConfig)

// CidrValidatorFn validates allowed_cidrs while ConfigStore.mu is held;
// callbacks MUST be non-reentrant and must never call ConfigStore methods.
pub type CidrValidatorFn = fn (csv string) !

fn join_cache_leaf(base string, leaf string) string {
	trimmed := base.trim_right('/')
	if trimmed.len == 0 {
		return '/${leaf}'
	}
	return '${trimmed}/${leaf}'
}

// set_apply_hook registers a non-reentrant commit hook invoked under ConfigStore.mu.
pub fn (mut s ConfigStore) set_apply_hook(hook ConfigApplyHook) {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	s.apply_hook = hook
}

// set_cidr_validator registers a non-reentrant allowed_cidrs validator invoked under ConfigStore.mu.
pub fn (mut s ConfigStore) set_cidr_validator(validator CidrValidatorFn) {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	s.cidr_validator = validator
}

// set_prefill_fp4_disabled records the env-level EXL3_PREFILL_FP4 disable policy.
// Call before applying explicit CLI --set overrides so --set prefill_nvfp4_enabled=true wins.
pub fn (mut s ConfigStore) set_prefill_fp4_disabled(disabled bool) {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	s.prefill_fp4_disabled = disabled
	if disabled {
		s.cfg.prefill_nvfp4_enabled = false
	}
}

// cuda_atomic_knobs projects the live hot-atomic toggles into the pure L0 DTO consumed by cuda.sync_atomic_knobs.
pub fn (c &RuntimeConfig) cuda_atomic_knobs() contracts.CudaAtomicKnobs {
	return contracts.CudaAtomicKnobs{
		prefill_nvfp4_enabled:     c.prefill_nvfp4_enabled
		moe_ballot_verify_enabled: c.moe_ballot_verify_enabled
		nvfp4_4over6_enabled:      c.nvfp4_4over6_enabled
		moe_lda_enabled:           c.moe_lda_enabled
		pdl_enabled:               c.pdl_enabled
		sealkv_max_splits:         effective_sealkv_max_splits(*c)
		deterministic:             c.deterministic
	}
}

pub fn (c RuntimeConfig) kv_policy_config() contracts.KvPolicyConfig {
	return contracts.KvPolicyConfig{
		sealkv_enabled:                c.sealkv_enabled
		sealkv_tail_pages:             c.sealkv_tail_pages
		xpool_reclaim:                 c.xpool_reclaim
		cow_snapshots:                 c.cow_snapshots
		dual_stream_dma:               c.dual_stream_dma
		photon_enabled:                c.photon_enabled
		duo_attn_enabled:              c.duo_attn_enabled
		duo_attn_retrieval_head_ratio: c.duo_attn_retrieval_head_ratio
		duo_attn_sink_tokens:          c.duo_attn_sink_tokens
		duo_attn_window_tokens:        c.duo_attn_window_tokens
		snap_kv_enabled:               c.snap_kv_enabled
		snap_kv_obs_window:            c.snap_kv_obs_window
		snap_kv_keep_ratio:            c.snap_kv_keep_ratio
		pyramid_kv_enabled:            c.pyramid_kv_enabled
		pyramid_kv_num_layers:         c.pyramid_kv_num_layers
		pyramid_kv_base_budget:        c.pyramid_kv_base_budget
		pyramid_kv_top_ratio:          c.pyramid_kv_top_ratio
		asym_cache_enabled:            c.asym_cache_enabled
		asym_cache_tile_align_pages:   c.asym_cache_tile_align_pages
	}
}
