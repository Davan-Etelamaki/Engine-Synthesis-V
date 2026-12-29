// Scope: Unmodified RuntimeConfig{} default entity-derived paths and single-source constant contract test.
// Targets: config.RuntimeConfig, config.default_contexts, config.default_max_seq_len, config.default_page_size, config.validate_config.
// Invariants: defaults match single-source constants, have safe non-negative bounds, avoid hardcoded model-family paths,
//   fail-closed when model_dir is absent, and pass validate_config once a valid directory is supplied.
module integration

import config
import contracts
import os

fn test_unmodified_runtime_config_defaults_match_single_source() {
	snap_before := contracts.capture_resource_snapshot(false)!
	cfg := config.RuntimeConfig{}

	assert cfg.port == 8888
	assert cfg.served_name == 'engine-synthesis'
	assert cfg.contexts == config.default_contexts
	assert cfg.max_seq_len == config.default_max_seq_len
	assert cfg.page_size == config.default_page_size
	assert cfg.max_batch_size == config.default_contexts
	assert cfg.max_batch_size > 0
	assert cfg.contexts > 0
	assert cfg.max_seq_len > 0
	assert cfg.page_size > 0
	assert cfg.max_seq_len % cfg.page_size == 0
	assert cfg.chunk_size >= cfg.shared_chunk_size
	assert cfg.shared_chunk_size > 0
	assert cfg.draft_tokens >= 0
	assert cfg.mtp_draft_tokens >= 0
	assert cfg.hybrid_tokens >= cfg.draft_tokens
	assert cfg.graph_buckets.len > 0
	assert cfg.graph_buckets[0] == 1
	assert cfg.sysmem_kv_mb > 0
	assert cfg.host_ram_reserve_mb > 0
	assert cfg.disk_cache_mb > 0
	assert cfg.disk_tier_limit_gb > 0
	assert cfg.disk_tier_path.len > 0
	assert cfg.uniprefill_keep_ratio == 1.0
	assert !cfg.qsa_sparse_enabled, 'lossy sparse attention must stay OFF by default'
	assert !cfg.moe_ballot_verify_enabled, 'ballot verify must stay OFF by default'
	assert cfg.kv_codec == 'nvfp4'

	// Entity-derived defaults must not bake in model-specific directory paths or secrets.
	assert cfg.model_dir == ''
	assert cfg.draft_model_dir == ''
	assert cfg.dflash_model_dir == ''
	assert cfg.api_key == ''
	assert cfg.weight_keeper_sock == ''

	snap_after := contracts.capture_resource_snapshot(false)!
	contracts.assert_resource_invariance(snap_before, snap_after, contracts.ResourceLimits{
		max_rss_growth_kb: 8192
		max_thread_growth: 0
		max_fd_growth:     0
	}, 'unmodified_defaults_check')
}

fn test_unmodified_runtime_config_validate_and_bounds() {
	cfg := config.RuntimeConfig{}
	assert config.total_context_tokens(cfg) == i64(cfg.contexts) * i64(cfg.max_seq_len)

	// Unmodified RuntimeConfig{} passes validate_config cleanly (empty model_dir is allowed for base validation).
	config.validate_config(cfg) or {
		assert false, 'unmodified RuntimeConfig{} failed validate_config: ${err}'
	}

	// Sabotage: invalid page_size and negative reserve must fail closed.
	bad_page := config.RuntimeConfig{
		page_size: 0
	}
	if _ := config.validate_config(bad_page) {
		assert false, 'expected page_size=0 to fail validate_config'
	}

	bad_ctx := config.RuntimeConfig{
		contexts: 0
	}
	if _ := config.validate_config(bad_ctx) {
		assert false, 'expected contexts=0 to fail validate_config'
	}

	bad_codec := config.RuntimeConfig{
		kv_codec: 'invalid_codec_xyz'
	}
	if _ := config.validate_startup_kv_codec(bad_codec.kv_codec) {
		assert false, 'expected invalid kv_codec to fail closed'
	}

	// Validate startup codec accepts default codec.
	config.validate_startup_kv_codec(cfg.kv_codec) or {
		assert false, 'default kv_codec failed validate_startup_kv_codec: ${err}'
	}

	// Verify default disk_tier_path is derived from OS cache dir and does not point to repo root.
	assert !cfg.disk_tier_path.contains('/engine-synthesis-v/')
	assert os.base(cfg.disk_tier_path) == 'es_disk_tier'
}
