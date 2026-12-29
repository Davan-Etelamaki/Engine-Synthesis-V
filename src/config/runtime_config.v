module config

import contracts
import math
import strconv
import sync

pub const default_contexts = 6
pub const default_max_seq_len = 393216
pub const default_page_size = 256

pub struct RuntimeConfig {
pub mut:
	epoch               u64
	port                int = 8888
	model_dir           string
	served_name         string = 'engine-synthesis'
	pooling_mode        string = 'mean'
	api_key             string
	max_batch_size      int = 6
	max_seq_len         int = default_max_seq_len
	total_kv_tokens     i64
	vram_reserve_gib    f64
	contexts            int  = default_contexts
	page_size           int  = default_page_size
	chunk_size          int  = 16384
	shared_chunk_size   int  = 4096
	draft_tokens        int  = 3
	mtp_draft_tokens    int  = 3
	hybrid_tokens       int  = 7
	gs_mmap_enabled     bool = true
	gs_mtp_ride         bool = true
	gs_union            bool = true
	min_gs_draft_len    int  = 3
	replay_max_tokens   int  = 1023
	replay_gate_rounds  int  = 1
	replay_relax_veto   bool = true
	replay_skip_mtp     bool = true
	replay_batch_cap    bool = true
	replay_ramp_cap     bool = true
	replay_hyst         bool = true
	replay_anchor_chunk bool = true
	sealkv_enabled      bool = true
	sealkv_tail_pages   int  = 1
	xpool_reclaim       bool = true
	cow_snapshots       bool = true
	gdn_staged          bool = true
	gdn_deltalog_window int  = 16
	hc_int8             bool = true
	hc_int4             bool = true
	gr_coop_enabled     bool = true
	pdl_enabled         bool = true
	// Base GDN SSM recurrent state storage precision (FP16 when true, FP32 when false).
	// Compatible with gdn_state_int8, which layers runtime INT8 decode compression over it.
	gdn_state_f16         bool = true
	mtp_shortlist_blocks  int
	prefill_nvfp4_enabled bool = true
	moe_spec_budget       int
	// Verified greedy-only tree dispatch (exact parity test; opt-out via knob).
	spec_tree_enabled     bool = true
	// Disabled by default: triangle-mix sparse prefill masks middle tokens on 8K needle recall.
	triangle_mix_start_qsa int
	uniprefill_keep_ratio  f32 = 1.0
	// Disabled by default: lossy top-64-page sparse attention drops >94% of context at 250K+ tokens.
	qsa_sparse_enabled                bool
	lm_head_screen_enabled            bool = true
	draft_lm_32k_enabled              bool = true
	batch_spec_enabled                bool
	spec_leviathan_enabled            bool = true
	batch_mr_splitkv_enabled          bool = true
	batch_homogeneous_sampler_enabled bool = true
	// Conditional block-2 chaining gated on joint confidence; opt-out via knob.
	dflash_block2_enabled             bool = true
	dflash_block2_thresh              f32 = 0.75
	dflash_confidence_thresh          f32 = 0.05
	dflash_tree_row_cost              f32 = 0.025
	dflash_target_layer_offset        int
	time_share_short_prompt_threshold int  = 256
	time_share_window_cap             int  = 1024
	time_share_decode_share           f32  = 0.70
	dflash_pres_penalty_enabled       bool = true
	// Row-wise signed INT8 MLP: rel_l2 4.1e-3 vs BF16 (wired in dflash_drafter.v); opt-out via knob.
	dflash_mlp_fp8                    bool = true
	dflash_banded_lm_enabled          bool = true
	// Enables runtime INT8 decode compression over the base GDN SSM state storage (gdn_state_f16);
	// not mutually exclusive with gdn_state_f16.
	gdn_state_int8 bool
	// Disabled by default: ballot verify measured 0.70-0.74x slower than standard MoE decode at rows=2..8.
	moe_ballot_verify_enabled        bool
	spec_adapt_k                     bool = true
	aux_stream_overlap               bool = true
	async_attn_enabled               bool
	async_attn_max_splits            int
	nvfp4_4over6_enabled             bool = true
	moe_lda_enabled                  bool = true
	gdn_state_ef_enabled             bool = true
	hydragen_prefix_enabled          bool = true
	suffix_replay_enabled            bool = true
	xgrammar_cache_enabled           bool = true
	sparse_spec_enabled              bool
	dual_stream_dma                  bool = true
	ple_hot_rows                     int  = 16384
	ple_markov_pref                  bool = true
	ple_gpu_resident                 bool = true
	moe_conf_topk                    bool
	moe_conf_thresh                  f32   = 0.92
	loop_passes                      int   = 1
	graph_buckets                    []int = [1, 2, 4, 6, 8, 16, 32, 48, 64, 128, 256]
	sysmem_kv_mb                     int   = 32768
	host_ram_reserve_mb              int   = 2048
	host_ram_limit_mb                int
	ev_draft_enabled                 bool  = true
	photon_enabled                   bool
	profile_stages                   bool
	sloweave_target_itl_ms           int    = 150
	disk_cache_mb                    int    = 51200
	disk_tier_path                   string = join_cache_leaf(private_cache_base_dir(), 'es_disk_tier')
	weight_keeper_sock               string
	disk_tier_limit_gb               int = 50
	gs_mmap_path                     string
	sysmem_recurrent_mb              int  = 4096
	recurrent_checkpoint_interval_pp int  = 32768
	sysmem_multimodal_mb             int  = 2048
	vision_enabled                   bool = true
	// MADV_WILLNEED preload of PLE mmap (RAM-admission guarded; opt-out via CLI/env).
	ngram_ram                        bool = true
	warmup                           bool   = true
	default_enable_thinking          string = 'auto'
	log_prompt                       bool
	log_chat_requests                bool
	loop_overlay_path                string
	draft_mode                       string = 'hybrid'
	loopcd_omega                     f32
	loopcd_ref                       int
	loop_cd_enabled                  bool
	loop_cd_delta_thresh             f32 = 0.02
	loop_cd_conf_thresh              f32 = 0.92
	loop_recur_gate                  f32
	answer_temp                      f32 = -1.0
	kva_split_layer                  int = -1
	lora_spec                        string
	abl_proj_path                    string
	draft_model_dir                  string
	dflash_model_dir                 string
	gdn_state_fp32_mask              u64
	gdn_state_fp8s_mode              int
	radix_tomography_refresh_interval int
	kv_wavefront_budget_enabled       bool
	think_tombstone_rope_enabled      bool
	prefix_wait_ms                   int
	cjk_head_block                   bool
	kv_resident_tokens               int
	embed_host                       bool
	// Wired scratch-safe chunk plan in arena/forward; opt-out only on legacy boot.
	prefill_head_alias               bool = true
	kv_codec                         string = 'nvfp4'
	// KV cache policy knobs (PageTable). DuoAttn/SnapKV/PyramidKV are enabled by
	// default: they only bias VRAM eviction retention (sink/window, observation
	// window + top retrieval-scored prefix, deep-layer budget) and never drop a
	// page (evictions demote to RAM with payload intact); policy-workload tests
	// prove preserved pages, budget floors, and ref-count/pin safety. Each is
	// hot-opt-out via its *_enabled knob.
	// AsymCache stays disabled: tile-aligning reclaim batches evicts extra cached
	// RAM pages (measured with ram_tier_limit_pages=4: one-page deficit evicts 4
	// pages and leaves 1 resident vs 4 resident/1 evicted when disabled), which
	// regresses cache residency; it is opt-in until a throughput gain is proven.
	duo_attn_enabled              bool  = true
	duo_attn_retrieval_head_ratio f32   = 0.25
	duo_attn_sink_tokens          int   = 4
	duo_attn_window_tokens        int   = 512
	snap_kv_enabled               bool  = true
	snap_kv_obs_window            int   = 32
	snap_kv_keep_ratio            f32   = 0.5
	pyramid_kv_enabled            bool  = true
	pyramid_kv_num_layers         int   = 48
	pyramid_kv_base_budget        int   = 4096
	pyramid_kv_top_ratio          f32   = 0.25
	asym_cache_enabled            bool
	asym_cache_tile_align_pages   int   = 4
	power_mode                    string = 'auto'
	deterministic                    bool
	prefill_yield_chunks             int
	gpu_health_interval_s            int  = 5
	stall_sentinel_s                 int  = 120
	exit_if_gpu_dead                 bool = true
	fault_log_path                   string
	request_log_path                 string
	request_log_max_mb               int = 64
	drop_cache_on_exit               bool
	prefill_profile                  string = 'balanced'
	demo_tiny                        bool
	cluster_hosts                    string
	metrics_token                    string
	allowed_cidrs                    string
	tls_cert_path                    string
	tls_key_path                     string
	otlp_endpoint                    string
	usage_json_path                  string
	tui_sixel                        bool
	ui_locale                        string = 'en'
	lifeline_ppid                    int
	ledger_path                      string
	server_tools_enabled             bool   = true
	searxng_url                      string = 'http://127.0.0.1:8080'
	web_fetch_allowed_nets           string
	obscura_bin                      string
	memory_data_dir                  string
	image_agent_blob_offload_dir     string
	guard_score_mode                 string = 'receipt'
	image_guard_mode                 string = 'replace'
	braid_kv_enabled                 bool   = true
	sgf_orbital_enabled              bool   = true
	relaxkv_rerope                   bool
	factorspec_fast_forward          bool
	selective_prefill_qkv_fp16       bool = true
	swarm_dynamic_batch_enabled      bool = true
}

@[heap]
pub struct ConfigStore {
mut:
	mu                   sync.RwMutex
	cfg                  RuntimeConfig
	apply_hook           ?ConfigApplyHook
	cidr_validator       ?CidrValidatorFn
	prefill_fp4_disabled bool
}

pub fn new_config_store(initial RuntimeConfig) &ConfigStore {
	mut cfg := initial
	if cfg.contexts <= 0 {
		cfg.contexts = default_contexts
	}
	if cfg.max_batch_size <= 0 {
		cfg.max_batch_size = cfg.contexts
	}
	if cfg.mtp_draft_tokens < 0 && cfg.draft_tokens >= 0 {
		cfg.mtp_draft_tokens = cfg.draft_tokens
	} else if cfg.draft_tokens < 0 && cfg.mtp_draft_tokens >= 0 {
		cfg.draft_tokens = cfg.mtp_draft_tokens
	}
	if cfg.disk_tier_limit_gb <= 0 && cfg.disk_cache_mb > 0 {
		cfg.disk_tier_limit_gb = (cfg.disk_cache_mb + 1023) / 1024
	} else if cfg.disk_cache_mb <= 0 && cfg.disk_tier_limit_gb > 0 {
		cfg.disk_cache_mb = cfg.disk_tier_limit_gb * 1024
	}
	return &ConfigStore{
		cfg: cfg
	}
}

pub fn (c &RuntimeConfig) knob_json_value(key string) string {
	return match key {
		'served_name' { jstr(c.served_name) }
		'api_key' { '""' }
		'chunk_size' { '${c.chunk_size}' }
		'shared_chunk_size' { '${c.shared_chunk_size}' }
		'draft_tokens' { '${c.draft_tokens}' }
		'mtp_draft_tokens' { '${c.mtp_draft_tokens}' }
		'hybrid_tokens' { '${c.hybrid_tokens}' }
		'gs_mmap_enabled' { '${c.gs_mmap_enabled}' }
		'gs_mtp_ride' { '${c.gs_mtp_ride}' }
		'gs_union' { '${c.gs_union}' }
		'ev_draft_enabled' { '${c.ev_draft_enabled}' }
		'photon_enabled' { '${c.photon_enabled}' }
		'profile_stages' { '${c.profile_stages}' }
		'sloweave_target_itl_ms' { '${c.sloweave_target_itl_ms}' }
		'min_gs_draft_len' { '${c.min_gs_draft_len}' }
		'replay_max_tokens' { '${c.replay_max_tokens}' }
		'replay_gate_rounds' { '${c.replay_gate_rounds}' }
		'replay_relax_veto' { '${c.replay_relax_veto}' }
		'replay_skip_mtp' { '${c.replay_skip_mtp}' }
		'replay_batch_cap' { '${c.replay_batch_cap}' }
		'replay_ramp_cap' { '${c.replay_ramp_cap}' }
		'replay_hyst' { '${c.replay_hyst}' }
		'replay_anchor_chunk' { '${c.replay_anchor_chunk}' }
		'sealkv_enabled' { '${c.sealkv_enabled}' }
		'sealkv_tail_pages' { '${c.sealkv_tail_pages}' }
		'xpool_reclaim' { '${c.xpool_reclaim}' }
		'cow_snapshots' { '${c.cow_snapshots}' }
		'gdn_staged' { '${c.gdn_staged}' }
		'gdn_deltalog_window' { '${c.gdn_deltalog_window}' }
		'hc_int8' { '${c.hc_int8}' }
		'hc_int4' { '${c.hc_int4}' }
		'gr_coop_enabled' { '${c.gr_coop_enabled}' }
		'pdl_enabled' { '${c.pdl_enabled}' }
		'mtp_shortlist_blocks' { '${c.mtp_shortlist_blocks}' }
		'prefill_nvfp4_enabled' { '${c.prefill_nvfp4_enabled}' }
		'moe_spec_budget' { '${c.moe_spec_budget}' }
		'spec_tree_enabled' { '${c.spec_tree_enabled}' }
		'triangle_mix_start_qsa' { '${c.triangle_mix_start_qsa}' }
		'uniprefill_keep_ratio' { '${c.uniprefill_keep_ratio:.3f}' }
		'qsa_sparse_enabled' { '${c.qsa_sparse_enabled}' }
		'lm_head_screen_enabled' { '${c.lm_head_screen_enabled}' }
		'draft_lm_32k_enabled' { '${c.draft_lm_32k_enabled}' }
		'batch_spec_enabled' { '${c.batch_spec_enabled}' }
		'spec_leviathan_enabled' { '${c.spec_leviathan_enabled}' }
		'batch_mr_splitkv_enabled' { '${c.batch_mr_splitkv_enabled}' }
		'batch_homogeneous_sampler_enabled' { '${c.batch_homogeneous_sampler_enabled}' }
		'dflash_block2_enabled' { '${c.dflash_block2_enabled}' }
		'dflash_block2_thresh' { '${c.dflash_block2_thresh:.3f}' }
		'dflash_confidence_thresh' { '${c.dflash_confidence_thresh:.3f}' }
		'dflash_tree_row_cost' { '${c.dflash_tree_row_cost:.3f}' }
		'dflash_target_layer_offset' { '${c.dflash_target_layer_offset}' }
		'time_share_short_prompt_threshold' { '${c.time_share_short_prompt_threshold}' }
		'time_share_window_cap' { '${c.time_share_window_cap}' }
		'time_share_decode_share' { '${c.time_share_decode_share:.3f}' }
		'dflash_pres_penalty_enabled' { '${c.dflash_pres_penalty_enabled}' }
		'dflash_mlp_fp8' { '${c.dflash_mlp_fp8}' }
		'dflash_banded_lm_enabled' { '${c.dflash_banded_lm_enabled}' }
		'gdn_state_int8' { '${c.gdn_state_int8}' }
		'moe_ballot_verify_enabled' { '${c.moe_ballot_verify_enabled}' }
		'spec_adapt_k' { '${c.spec_adapt_k}' }
		'aux_stream_overlap' { '${c.aux_stream_overlap}' }
		'async_attn_enabled' { '${c.async_attn_enabled}' }
		'async_attn_max_splits' { '${c.async_attn_max_splits}' }
		'nvfp4_4over6_enabled' { '${c.nvfp4_4over6_enabled}' }
		'moe_lda_enabled' { '${c.moe_lda_enabled}' }
		'gdn_state_ef_enabled' { '${c.gdn_state_ef_enabled}' }
		'hydragen_prefix_enabled' { '${c.hydragen_prefix_enabled}' }
		'suffix_replay_enabled' { '${c.suffix_replay_enabled}' }
		'xgrammar_cache_enabled' { '${c.xgrammar_cache_enabled}' }
		'sparse_spec_enabled' { '${c.sparse_spec_enabled}' }
		'dual_stream_dma' { '${c.dual_stream_dma}' }
		'ple_markov_pref' { '${c.ple_markov_pref}' }
		'ple_gpu_resident' { '${c.ple_gpu_resident}' }
		'moe_conf_topk' { '${c.moe_conf_topk}' }
		'moe_conf_thresh' { '${c.moe_conf_thresh:.3f}' }
		'loop_passes' { '${c.loop_passes}' }
		'graph_buckets' {
			mut parts := []string{cap: c.graph_buckets.len}
			for b in c.graph_buckets {
				parts << '${b}'
			}
			jstr(parts.join(','))
		}
		'disk_tier_limit_gb' { '${c.disk_tier_limit_gb}' }
		'disk_cache_mb' { '${c.disk_cache_mb}' }
		'vram_reserve_gib' { '${c.vram_reserve_gib:.2f}' }
		'port' { '${c.port}' }
		'model_dir' { jstr(c.model_dir) }
		'max_batch_size' { '${c.max_batch_size}' }
		'max_seq_len' { '${c.max_seq_len}' }
		'total_kv_tokens' { '${c.total_kv_tokens}' }
		'contexts' { '${c.contexts}' }
		'page_size' { '${c.page_size}' }
		'ple_hot_rows' { '${c.ple_hot_rows}' }
		'sysmem_kv_mb' { '${c.sysmem_kv_mb}' }
		'host_ram_reserve_mb' { '${c.host_ram_reserve_mb}' }
		'host_ram_limit_mb' { '${c.host_ram_limit_mb}' }
		'gs_mmap_path' { jstr(c.gs_mmap_path) }
		'disk_tier_path' { jstr(c.disk_tier_path) }
		'weight_keeper_sock' { jstr(c.weight_keeper_sock) }
		'gdn_state_f16' { '${c.gdn_state_f16}' }
		'sysmem_recurrent_mb' { '${c.sysmem_recurrent_mb}' }
		'recurrent_checkpoint_interval_pp' { '${c.recurrent_checkpoint_interval_pp}' }
		'sysmem_multimodal_mb' { '${c.sysmem_multimodal_mb}' }
		'vision_enabled' { '${c.vision_enabled}' }
		'ngram_ram' { '${c.ngram_ram}' }
		'warmup' { '${c.warmup}' }
		'default_enable_thinking' { jstr(c.default_enable_thinking) }
		'log_prompt' { '${c.log_prompt}' }
		'log_chat_requests' { '${c.log_chat_requests}' }
		'loop_overlay_path' { jstr(c.loop_overlay_path) }
		'draft_mode' { jstr(c.draft_mode) }
		'loopcd_omega' { '${c.loopcd_omega:.3f}' }
		'loopcd_ref' { '${c.loopcd_ref}' }
		'loop_cd_enabled' { '${c.loop_cd_enabled}' }
		'loop_cd_delta_thresh' { '${c.loop_cd_delta_thresh:.3f}' }
		'loop_cd_conf_thresh' { '${c.loop_cd_conf_thresh:.3f}' }
		'loop_recur_gate' { '${c.loop_recur_gate:.3f}' }
		'answer_temp' { '${c.answer_temp:.3f}' }
		'kva_split_layer' { '${c.kva_split_layer}' }
		'lora_spec' { jstr(c.lora_spec) }
		'abl_proj_path' { jstr(c.abl_proj_path) }
		'draft_model_dir' { jstr(c.draft_model_dir) }
		'dflash_model_dir' { jstr(c.dflash_model_dir) }
		'gdn_state_fp32_mask' { '${c.gdn_state_fp32_mask}' }
		'gdn_state_fp8s_mode' { '${c.gdn_state_fp8s_mode}' }
		'radix_tomography_refresh_interval' { '${c.radix_tomography_refresh_interval}' }
		'kv_wavefront_budget_enabled' { '${c.kv_wavefront_budget_enabled}' }
		'think_tombstone_rope_enabled' { '${c.think_tombstone_rope_enabled}' }
		'prefix_wait_ms' { '${c.prefix_wait_ms}' }
		'cjk_head_block' { '${c.cjk_head_block}' }
		'kv_resident_tokens' { '${c.kv_resident_tokens}' }
		'embed_host' { '${c.embed_host}' }
		'prefill_head_alias' { '${c.prefill_head_alias}' }
		'kv_codec' { jstr(c.kv_codec) }
		'duo_attn_enabled' { '${c.duo_attn_enabled}' }
		'duo_attn_retrieval_head_ratio' { '${c.duo_attn_retrieval_head_ratio:.3f}' }
		'duo_attn_sink_tokens' { '${c.duo_attn_sink_tokens}' }
		'duo_attn_window_tokens' { '${c.duo_attn_window_tokens}' }
		'snap_kv_enabled' { '${c.snap_kv_enabled}' }
		'snap_kv_obs_window' { '${c.snap_kv_obs_window}' }
		'snap_kv_keep_ratio' { '${c.snap_kv_keep_ratio:.3f}' }
		'pyramid_kv_enabled' { '${c.pyramid_kv_enabled}' }
		'pyramid_kv_num_layers' { '${c.pyramid_kv_num_layers}' }
		'pyramid_kv_base_budget' { '${c.pyramid_kv_base_budget}' }
		'pyramid_kv_top_ratio' { '${c.pyramid_kv_top_ratio:.3f}' }
		'asym_cache_enabled' { '${c.asym_cache_enabled}' }
		'asym_cache_tile_align_pages' { '${c.asym_cache_tile_align_pages}' }
		'pooling_mode' { jstr(c.pooling_mode) }
		'power_mode' { jstr(c.power_mode) }
		'deterministic' { '${c.deterministic}' }
		'prefill_yield_chunks' { '${c.prefill_yield_chunks}' }
		'gpu_health_interval_s' { '${c.gpu_health_interval_s}' }
		'stall_sentinel_s' { '${c.stall_sentinel_s}' }
		'exit_if_gpu_dead' { '${c.exit_if_gpu_dead}' }
		'fault_log_path' { jstr(c.fault_log_path) }
		'request_log_path' { jstr(c.request_log_path) }
		'request_log_max_mb' { '${c.request_log_max_mb}' }
		'drop_cache_on_exit' { '${c.drop_cache_on_exit}' }
		'prefill_profile' { jstr(c.prefill_profile) }
		'demo_tiny' { '${c.demo_tiny}' }
		'cluster_hosts' { jstr(c.cluster_hosts) }
		'metrics_token' { '""' }
		'allowed_cidrs' { jstr(c.allowed_cidrs) }
		'tls_cert_path' { jstr(c.tls_cert_path) }
		'tls_key_path' { jstr(c.tls_key_path) }
		'otlp_endpoint' { jstr(c.otlp_endpoint) }
		'usage_json_path' { jstr(c.usage_json_path) }
		'tui_sixel' { '${c.tui_sixel}' }
		'ui_locale' { jstr(c.ui_locale) }
		'lifeline_ppid' { '${c.lifeline_ppid}' }
		'ledger_path' { jstr(c.ledger_path) }
		'server_tools_enabled' { '${c.server_tools_enabled}' }
		'searxng_url' { jstr(c.searxng_url) }
		'web_fetch_allowed_nets' { jstr(c.web_fetch_allowed_nets) }
		'obscura_bin' { jstr(c.obscura_bin) }
		'memory_data_dir' { jstr(c.memory_data_dir) }
		'image_agent_blob_offload_dir' { jstr(c.image_agent_blob_offload_dir) }
		'guard_score_mode' { jstr(c.guard_score_mode) }
		'image_guard_mode' { jstr(c.image_guard_mode) }
		'braid_kv_enabled' { '${c.braid_kv_enabled}' }
		'sgf_orbital_enabled' { '${c.sgf_orbital_enabled}' }
		'relaxkv_rerope' { '${c.relaxkv_rerope}' }
		'factorspec_fast_forward' { '${c.factorspec_fast_forward}' }
		'selective_prefill_qkv_fp16' { '${c.selective_prefill_qkv_fp16}' }
		'swarm_dynamic_batch_enabled' { '${c.swarm_dynamic_batch_enabled}' }
		else { 'null' }
	}
}

pub fn (c &RuntimeConfig) knobs_json(include_descriptors bool) string {
	descs := knob_descriptors()
	names := knob_names_sorted()
	mut out := '{"epoch":${c.epoch},"graph_buckets_empty":${c.graph_buckets.len == 0}'
	for name in names {
		d := descs[name] or { continue }
		if d.write_only {
			continue
		}
		out += ',${jstr(name)}:${c.knob_json_value(name)}'
	}
	if include_descriptors {
		out += ',"descriptors":${knob_descriptors_json()}'
	}
	out += '}'
	return out
}

pub fn total_context_tokens(cfg RuntimeConfig) i64 {
	if cfg.total_kv_tokens > 0 {
		return cfg.total_kv_tokens
	}
	ctx := if cfg.contexts > 0 { cfg.contexts } else { default_contexts }
	return i64(ctx) * i64(cfg.max_seq_len)
}

pub fn validate_config(cfg RuntimeConfig) ! {
	if cfg.port <= 0 || cfg.port > 65535 {
		return error('invalid port: ${cfg.port}')
	}
	if cfg.served_name.trim_space().len == 0 {
		return error('served_name must not be empty')
	}
	if cfg.max_batch_size < 1 || cfg.max_batch_size > 4096 || cfg.contexts < 1 || cfg.contexts > 4096 {
		return error('max_batch_size and contexts must be in 1..4096, got batch=${cfg.max_batch_size} contexts=${cfg.contexts}')
	}
	if cfg.max_seq_len < 64 || cfg.max_seq_len > 393216 {
		return error('max_seq_len must be in 64..393216, got ${cfg.max_seq_len}')
	}
	if cfg.total_kv_tokens < 0 {
		return error('total_kv_tokens must be >= 0, got ${cfg.total_kv_tokens}')
	}
	if cfg.page_size <= 0 || (cfg.page_size & (cfg.page_size - 1)) != 0 {
		return error('page_size must be a positive power of 2, got ${cfg.page_size}')
	}
	// EXL3_PAGE_SIZE is honored into cfg.page_size, but only 256 is currently
	// executable: loader.plan_model_arenas reserves the sealkv_fp16_sink_tail
	// region assuming 256-token pages (max_batch * 2 * 256 * kv_heads * head_dim),
	// so any other value silently under/over-sizes that arena. Reject loudly
	// instead of mis-sizing; revisit when the reservation is page_size-aware.
	if cfg.page_size != default_page_size {
		return error('page_size ${cfg.page_size} is not supported: KV arena + sealkv sink-tail sizing assume ${default_page_size}-token pages; only page_size=${default_page_size} boots today')
	}
	if cfg.sealkv_tail_pages < 1 || cfg.sealkv_tail_pages > 16 {
		return error('sealkv_tail_pages must be in 1..16, got ${cfg.sealkv_tail_pages}')
	}
	if cfg.loop_passes < 1 || cfg.loop_passes > 4 {
		return error('loop_passes must be 1..4, got ${cfg.loop_passes}')
	}
	if cfg.draft_tokens < 0 || cfg.draft_tokens > 32 {
		return error('draft_tokens must be in 0..32, got ${cfg.draft_tokens}')
	}
	if cfg.mtp_draft_tokens < 0 || cfg.mtp_draft_tokens > 32 {
		return error('mtp_draft_tokens must be in 0..32, got ${cfg.mtp_draft_tokens}')
	}
	if cfg.hybrid_tokens < 1 || cfg.hybrid_tokens > 64 {
		return error('hybrid_tokens must be in 1..64, got ${cfg.hybrid_tokens}')
	}
	if cfg.sloweave_target_itl_ms < 5 || cfg.sloweave_target_itl_ms > 500 {
		return error('sloweave_target_itl_ms must be in 5..500, got ${cfg.sloweave_target_itl_ms}')
	}
	if cfg.min_gs_draft_len < 1 || cfg.min_gs_draft_len > 32 {
		return error('min_gs_draft_len must be in 1..32, got ${cfg.min_gs_draft_len}')
	}
	if cfg.replay_max_tokens < 1 || cfg.replay_max_tokens > 4096 {
		return error('replay_max_tokens must be in 1..4096, got ${cfg.replay_max_tokens}')
	}
	if cfg.replay_gate_rounds < 0 || cfg.replay_gate_rounds > 16 {
		return error('replay_gate_rounds must be in 0..16, got ${cfg.replay_gate_rounds}')
	}
	if math.is_nan(f64(cfg.moe_conf_thresh)) || math.is_inf(f64(cfg.moe_conf_thresh), 0)
		|| cfg.moe_conf_thresh < 0.0 || cfg.moe_conf_thresh > 1.0 {
		return error('moe_conf_thresh must be a finite value in 0.0..1.0, got ${cfg.moe_conf_thresh}')
	}
	if math.is_nan(cfg.vram_reserve_gib) || math.is_inf(cfg.vram_reserve_gib, 0)
		|| cfg.vram_reserve_gib < 0.0 || cfg.vram_reserve_gib > 64.0 {
		return error('vram_reserve_gib must be a finite value in 0.0..64.0, got ${cfg.vram_reserve_gib}')
	}
	if cfg.chunk_size < 64 || cfg.chunk_size > cfg.max_seq_len || cfg.shared_chunk_size < 64 || cfg.shared_chunk_size > cfg.chunk_size {
		return error('invalid chunk sizes: chunk=${cfg.chunk_size} shared=${cfg.shared_chunk_size}')
	}
	// An EMPTY graph_buckets set is legal and means CUDA graphs are disabled
	// (EXL3_GRAPH_BUCKETS=0). The eager launch path already handles it:
	// server/http.v gates batch.use_cuda_graph on graph_buckets.len > 0, and
	// qwen4_exp.v forward() requires bucket > 0 in can_graph, so rows > 0
	// decode falls through to execute_layer_pipeline without capture.
	for b in cfg.graph_buckets {
		if b < 1 || b > 8192 {
			return error('graph_buckets values must be in 1..8192, got ${b}')
		}
	}
	if cfg.disk_tier_limit_gb < 0 || cfg.disk_tier_limit_gb > 16384 {
		return error('disk_tier_limit_gb must be in 0..16384, got ${cfg.disk_tier_limit_gb}')
	}
	if cfg.disk_cache_mb < 0 || cfg.disk_cache_mb > 16777216 {
		return error('disk_cache_mb must be in 0..16777216, got ${cfg.disk_cache_mb}')
	}
	if cfg.sysmem_kv_mb < 0 || cfg.sysmem_kv_mb > 2097152 {
		return error('sysmem_kv_mb must be in 0..2097152, got ${cfg.sysmem_kv_mb}')
	}
	if cfg.host_ram_reserve_mb < 0 || cfg.host_ram_reserve_mb > 524288 {
		return error('host_ram_reserve_mb must be in 0..524288, got ${cfg.host_ram_reserve_mb}')
	}
	if cfg.host_ram_limit_mb < 0 || cfg.host_ram_limit_mb > 16777216 {
		return error('host_ram_limit_mb must be in 0..16777216, got ${cfg.host_ram_limit_mb}')
	}
	if cfg.ple_hot_rows < 0 || cfg.ple_hot_rows > 1048576 {
		return error('ple_hot_rows must be in 0..1048576, got ${cfg.ple_hot_rows}')
	}
	if cfg.gdn_deltalog_window !in [0, 8, 16] {
		return error('gdn_deltalog_window must be 0, 8, or 16, got ${cfg.gdn_deltalog_window}')
	}
	if cfg.mtp_shortlist_blocks < 0 || cfg.mtp_shortlist_blocks > 1940 {
		return error('mtp_shortlist_blocks must be in 0..1940, got ${cfg.mtp_shortlist_blocks}')
	}
	if cfg.moe_spec_budget < 0 || cfg.moe_spec_budget > 512 {
		return error('moe_spec_budget must be in 0..512, got ${cfg.moe_spec_budget}')
	}
	if cfg.triangle_mix_start_qsa < 0 || cfg.triangle_mix_start_qsa > 64 {
		return error('triangle_mix_start_qsa must be in 0..64, got ${cfg.triangle_mix_start_qsa}')
	}
	if math.is_nan(f64(cfg.uniprefill_keep_ratio)) || math.is_inf(f64(cfg.uniprefill_keep_ratio), 0)
		|| cfg.uniprefill_keep_ratio < 0.25 || cfg.uniprefill_keep_ratio > 1.0 {
		return error('uniprefill_keep_ratio must be a finite value in 0.25..1.0, got ${cfg.uniprefill_keep_ratio}')
	}
	for name, fv in {
		'dflash_block2_thresh':     f64(cfg.dflash_block2_thresh)
		'dflash_confidence_thresh': f64(cfg.dflash_confidence_thresh)
		'dflash_tree_row_cost':     f64(cfg.dflash_tree_row_cost)
		'time_share_decode_share':  f64(cfg.time_share_decode_share)
	} {
		if math.is_nan(fv) || math.is_inf(fv, 0) {
			return error('${name} must be finite, got ${fv}')
		}
	}
	if cfg.async_attn_max_splits < 0 || cfg.async_attn_max_splits > 128 {
		return error('async_attn_max_splits must be in 0..128, got ${cfg.async_attn_max_splits}')
	}
	if cfg.sysmem_recurrent_mb < 0 || cfg.sysmem_recurrent_mb > 524288 {
		return error('sysmem_recurrent_mb must be in 0..524288, got ${cfg.sysmem_recurrent_mb}')
	}
	if cfg.recurrent_checkpoint_interval_pp < 0 || cfg.recurrent_checkpoint_interval_pp > 262144 {
		return error('recurrent_checkpoint_interval_pp must be in 0..262144, got ${cfg.recurrent_checkpoint_interval_pp}')
	}
	if cfg.sysmem_multimodal_mb < 0 || cfg.sysmem_multimodal_mb > 65536 {
		return error('sysmem_multimodal_mb must be in 0..65536, got ${cfg.sysmem_multimodal_mb}')
	}
	if cfg.default_enable_thinking !in ['auto', 'true', 'false'] {
		return error('default_enable_thinking must be auto, true, or false, got ${cfg.default_enable_thinking}')
	}
	if cfg.draft_mode !in ['mtp', 'hybrid', 'dflash', 'ngram', 'off'] {
		return error('draft_mode must be mtp, hybrid, dflash, ngram, or off, got ${cfg.draft_mode}')
	}
	if math.is_nan(f64(cfg.loopcd_omega)) || math.is_inf(f64(cfg.loopcd_omega), 0)
		|| cfg.loopcd_omega < 0.0 || cfg.loopcd_omega > 2.0 {
		return error('loopcd_omega must be a finite value in 0.0..2.0, got ${cfg.loopcd_omega}')
	}
	if cfg.loopcd_ref < 0 || cfg.loopcd_ref > 4 {
		return error('loopcd_ref must be in 0..4, got ${cfg.loopcd_ref}')
	}
	if math.is_nan(f64(cfg.loop_cd_delta_thresh)) || math.is_inf(f64(cfg.loop_cd_delta_thresh), 0)
		|| cfg.loop_cd_delta_thresh < 0.0 || cfg.loop_cd_delta_thresh > 1.0 {
		return error('loop_cd_delta_thresh must be a finite value in 0.0..1.0, got ${cfg.loop_cd_delta_thresh}')
	}
	if math.is_nan(f64(cfg.loop_cd_conf_thresh)) || math.is_inf(f64(cfg.loop_cd_conf_thresh), 0)
		|| cfg.loop_cd_conf_thresh < 0.0 || cfg.loop_cd_conf_thresh > 1.0 {
		return error('loop_cd_conf_thresh must be a finite value in 0.0..1.0, got ${cfg.loop_cd_conf_thresh}')
	}
	if math.is_nan(f64(cfg.loop_recur_gate)) || math.is_inf(f64(cfg.loop_recur_gate), 0)
		|| cfg.loop_recur_gate < 0.0 || cfg.loop_recur_gate > 1.0 {
		return error('loop_recur_gate must be a finite value in 0.0..1.0, got ${cfg.loop_recur_gate}')
	}
	if math.is_nan(f64(cfg.answer_temp)) || math.is_inf(f64(cfg.answer_temp), 0)
		|| cfg.answer_temp < -1.0 || cfg.answer_temp > 2.0 {
		return error('answer_temp must be a finite value in -1.0..2.0, got ${cfg.answer_temp}')
	}
	if cfg.kva_split_layer < -1 || cfg.kva_split_layer > 128 {
		return error('kva_split_layer must be in -1..128, got ${cfg.kva_split_layer}')
	}
	if cfg.kv_resident_tokens < 0 || cfg.kv_resident_tokens > 393216 {
		return error('kv_resident_tokens must be in 0..393216, got ${cfg.kv_resident_tokens}')
	}
	if cfg.kv_codec !in ['nvfp4', 'fp8', 'fp8_e4m3', 'q8', 'k8v8', 'k8v4', 'k4v4', 'turbo4', 'fp16',
		'tq3', 'tq4', 'aqua_kv'] {
		return error('kv_codec must be nvfp4, fp8, fp8_e4m3, q8, k8v8, k8v4, k4v4, turbo4, fp16, tq3, tq4, or aqua_kv, got ${cfg.kv_codec}')
	}
	if math.is_nan(f32(cfg.duo_attn_retrieval_head_ratio)) || math.is_inf(f32(cfg.duo_attn_retrieval_head_ratio), 0)
		|| cfg.duo_attn_retrieval_head_ratio < 0.0 || cfg.duo_attn_retrieval_head_ratio > 1.0 {
		return error('duo_attn_retrieval_head_ratio must be a finite value in 0.0..1.0, got ${cfg.duo_attn_retrieval_head_ratio}')
	}
	if cfg.duo_attn_sink_tokens < 0 || cfg.duo_attn_sink_tokens > 4096 {
		return error('duo_attn_sink_tokens must be in 0..4096, got ${cfg.duo_attn_sink_tokens}')
	}
	if cfg.duo_attn_window_tokens < 0 || cfg.duo_attn_window_tokens > 393216 {
		return error('duo_attn_window_tokens must be in 0..393216, got ${cfg.duo_attn_window_tokens}')
	}
	if cfg.snap_kv_obs_window < 0 || cfg.snap_kv_obs_window > 393216 {
		return error('snap_kv_obs_window must be in 0..393216, got ${cfg.snap_kv_obs_window}')
	}
	if math.is_nan(f32(cfg.snap_kv_keep_ratio)) || math.is_inf(f32(cfg.snap_kv_keep_ratio), 0)
		|| cfg.snap_kv_keep_ratio < 0.0 || cfg.snap_kv_keep_ratio > 1.0 {
		return error('snap_kv_keep_ratio must be a finite value in 0.0..1.0, got ${cfg.snap_kv_keep_ratio}')
	}
	if cfg.pyramid_kv_num_layers < 1 || cfg.pyramid_kv_num_layers > 512 {
		return error('pyramid_kv_num_layers must be in 1..512, got ${cfg.pyramid_kv_num_layers}')
	}
	if cfg.pyramid_kv_base_budget < 1 || cfg.pyramid_kv_base_budget > 393216 {
		return error('pyramid_kv_base_budget must be in 1..393216, got ${cfg.pyramid_kv_base_budget}')
	}
	if math.is_nan(f32(cfg.pyramid_kv_top_ratio)) || math.is_inf(f32(cfg.pyramid_kv_top_ratio), 0)
		|| cfg.pyramid_kv_top_ratio < 0.0 || cfg.pyramid_kv_top_ratio > 1.0 {
		return error('pyramid_kv_top_ratio must be a finite value in 0.0..1.0, got ${cfg.pyramid_kv_top_ratio}')
	}
	if cfg.asym_cache_tile_align_pages < 1 || cfg.asym_cache_tile_align_pages > 64 {
		return error('asym_cache_tile_align_pages must be in 1..64, got ${cfg.asym_cache_tile_align_pages}')
	}
	if cfg.pooling_mode !in ['mean', 'last'] {
		return error('pooling_mode must be mean or last, got ${cfg.pooling_mode}')
	}
	if cfg.power_mode !in ['full', 'auto', 'eco'] {
		return error('power_mode must be full, auto, or eco, got ${cfg.power_mode}')
	}
	if cfg.prefill_yield_chunks < 0 || cfg.prefill_yield_chunks > 64 {
		return error('prefill_yield_chunks must be in 0..64, got ${cfg.prefill_yield_chunks}')
	}
	if cfg.gpu_health_interval_s < 1 || cfg.gpu_health_interval_s > 3600 {
		return error('gpu_health_interval_s must be in 1..3600, got ${cfg.gpu_health_interval_s}')
	}
	if cfg.stall_sentinel_s < 0 || cfg.stall_sentinel_s > 86400 {
		return error('stall_sentinel_s must be in 0..86400, got ${cfg.stall_sentinel_s}')
	}
	if cfg.request_log_max_mb < 1 || cfg.request_log_max_mb > 4096 {
		return error('request_log_max_mb must be in 1..4096, got ${cfg.request_log_max_mb}')
	}
	if cfg.prefill_profile !in ['balanced', 'low_latency', 'throughput', 'eco'] {
		return error('prefill_profile must be balanced, low_latency, throughput, or eco, got ${cfg.prefill_profile}')
	}
	if cfg.gdn_state_fp8s_mode < 0 || cfg.gdn_state_fp8s_mode > 2 {
		return error('gdn_state_fp8s_mode must be in 0..2, got ${cfg.gdn_state_fp8s_mode}')
	}
	if cfg.radix_tomography_refresh_interval < 0 || cfg.radix_tomography_refresh_interval > 4096 {
		return error('radix_tomography_refresh_interval must be in 0..4096, got ${cfg.radix_tomography_refresh_interval}')
	}
	if cfg.prefix_wait_ms < 0 || cfg.prefix_wait_ms > 5000 {
		return error('prefix_wait_ms must be in 0..5000, got ${cfg.prefix_wait_ms}')
	}
	if cfg.guard_score_mode !in ['off', 'receipt', 'enforce'] {
		return error('guard_score_mode must be off, receipt, or enforce, got ${cfg.guard_score_mode}')
	}
	if cfg.image_guard_mode !in ['upscale', 'replace', 'reject'] {
		return error('image_guard_mode must be upscale, replace, or reject, got ${cfg.image_guard_mode}')
	}
}

// effective_vram_reserve_gib computes the default proportional VRAM reserve:
// max(1.5 GiB, total_vram_gib / 32.0) when explicit_reserve_gib <= 0, honoring
// any explicit positive --vram-reserve-gib override.
pub fn effective_vram_reserve_gib(explicit_reserve_gib f64, total_vram_gib f64) f64 {
	if explicit_reserve_gib > 0.0 {
		return explicit_reserve_gib
	}
	prop := total_vram_gib / 32.0
	return if prop > 1.5 { prop } else { 1.5 }
}

// validate_startup_kv_codec rejects unimplemented GPU KV codecs at startup
// instead of silently falling back to NVFP4.
pub fn validate_startup_kv_codec(raw string) ! {
	c := raw.trim_space().to_lower()
	if c in ['nvfp4', 'fp16'] {
		return
	}
	return error('unsupported --kv-codec "${raw}": only implemented GPU paged KV codecs (nvfp4, fp16) are supported at startup')
}

pub fn apply_prefill_profile(mut cfg RuntimeConfig, raw_profile string) ! {
	apply_prefill_profile_fp4(mut cfg, raw_profile, true)!
}

fn apply_prefill_profile_fp4(mut cfg RuntimeConfig, raw_profile string, prefill_nvfp4 bool) ! {
	p := raw_profile.trim_space().to_lower()
	match p {
		'balanced', 'default' {
			cfg.prefill_profile = 'balanced'
			cfg.chunk_size = 16384
			cfg.shared_chunk_size = 4096
			cfg.prefill_yield_chunks = 0
			cfg.prefill_nvfp4_enabled = prefill_nvfp4
			cfg.sloweave_target_itl_ms = 150
		}
		'low_latency', 'interactive', 'latency' {
			cfg.prefill_profile = 'low_latency'
			cfg.chunk_size = 4096
			cfg.shared_chunk_size = 2048
			cfg.prefill_yield_chunks = 2
			cfg.prefill_nvfp4_enabled = prefill_nvfp4
			cfg.sloweave_target_itl_ms = 50
		}
		'throughput', 'batch', 'max_throughput' {
			cfg.prefill_profile = 'throughput'
			cfg.chunk_size = 32768
			cfg.shared_chunk_size = 8192
			cfg.prefill_yield_chunks = 0
			cfg.prefill_nvfp4_enabled = prefill_nvfp4
			cfg.sloweave_target_itl_ms = 250
		}
		'eco', 'memory', 'low_mem' {
			cfg.prefill_profile = 'eco'
			cfg.chunk_size = 2048
			cfg.shared_chunk_size = 1024
			cfg.prefill_yield_chunks = 4
			cfg.prefill_nvfp4_enabled = prefill_nvfp4
			cfg.sloweave_target_itl_ms = 200
		}
		else {
			return error(tag_violation('prefill_profile must be balanced, low_latency, throughput, or eco: ${raw_profile}',
				'prefill_profile', 'enum_values', '{"enum_values":["balanced","low_latency","throughput","eco"]}'))
		}
	}
	if cfg.chunk_size > cfg.max_seq_len {
		cfg.chunk_size = cfg.max_seq_len
	}
	if cfg.shared_chunk_size > cfg.chunk_size {
		cfg.shared_chunk_size = cfg.chunk_size
	}
}

pub fn apply_demo_tiny_defaults(mut cfg RuntimeConfig) {
	cfg.demo_tiny = true
	if cfg.served_name == 'engine-synthesis' || cfg.served_name.len == 0 {
		cfg.served_name = 'esv-demo-tiny'
	}
	cfg.model_dir = ''
	cfg.max_batch_size = 2
	cfg.contexts = 2
	cfg.max_seq_len = 2048
	cfg.chunk_size = 512
	cfg.shared_chunk_size = 256
	cfg.sysmem_kv_mb = 64
	cfg.sysmem_recurrent_mb = 16
	cfg.sysmem_multimodal_mb = 16
	cfg.disk_cache_mb = 0
	cfg.disk_tier_limit_gb = 0
	cfg.warmup = false
}

pub fn (mut s ConfigStore) snapshot() RuntimeConfig {
	s.mu.rlock()
	defer {
		s.mu.runlock()
	}
	mut snap := s.cfg
	snap.graph_buckets = s.cfg.graph_buckets.clone()
	return snap
}

fn parse_bool(val string, key string) !bool {
	v := val.trim_space().to_lower()
	return match v {
		'1', 'true', 'yes', 'on' { true }
		'0', 'false', 'no', 'off' { false }
		else {
			error(tag_violation('invalid boolean value: ${val}', key, 'parse', '{"enum_values":["true","false"]}'))
		}
	}
}

fn parse_int_range(val string, min_v int, max_v int, name string) !int {
	parsed := strconv.atoi(val.trim_space()) or {
		return error(tag_violation('invalid integer for ${name}: ${val}', name, 'parse', '{"type":"int"}'))
	}
	if parsed < min_v || parsed > max_v {
		return error(tag_violation('${name} out of range [${min_v}..${max_v}]: ${parsed}',
			name, 'range', '{"min":${min_v},"max":${max_v}}'))
	}
	return parsed
}

// parse_desc_int validates an int knob against its descriptor's static bounds —
// the descriptor table is the single source; the 400 cites the served bounds.
fn parse_desc_int(val string, key string) !int {
	d := knob_descriptors()[key] or {
		return error('unknown knob: ${key}')
	}
	return parse_int_range(val, int(d.min_v), int(d.max_v), key)!
}

fn parse_desc_float(val string, key string) !f64 {
	d := knob_descriptors()[key] or {
		return error('unknown knob: ${key}')
	}
	f := strconv.atof64(val.trim_space()) or {
		return error(tag_violation('invalid float for ${key}: ${val}', key, 'parse', '{"type":"float"}'))
	}
	if math.is_nan(f) || math.is_inf(f, 0) {
		return error(tag_violation('${key} must be a finite float: ${val}', key, 'finite', '{"type":"float"}'))
	}
	if f < d.min_v || f > d.max_v {
		return error(tag_violation('${key} out of range [${fmt_num(d.min_v)}..${fmt_num(d.max_v)}]: ${f}',
			key, 'range', '{"min":${fmt_num(d.min_v)},"max":${fmt_num(d.max_v)}}'))
	}
	return f
}

pub fn parse_buckets(val string) ![]int {
	sentinel := val.trim_space().to_lower()
	if sentinel in ['', '0', 'off', 'false', 'no'] {
		return []int{} // explicit disable: empty bucket set == CUDA graphs off
	}
	parts := val.split(',')
	mut out := []int{cap: parts.len}
	for p in parts {
		t := p.trim_space()
		if t.len == 0 {
			continue
		}
		v := parse_int_range(t, int(knob_descriptors()['graph_buckets']!.min_v), int(knob_descriptors()['graph_buckets']!.max_v), 'graph_buckets')!
		out << v
	}
	if out.len == 0 {
		return error(tag_violation('graph_buckets must contain at least one positive integer', 'graph_buckets', 'parse', '{"type":"list_int"}'))
	}
	out.sort()
	return out
}

pub fn effective_sealkv_max_splits(cfg RuntimeConfig) i32 {
	if cfg.async_attn_max_splits > 0 {
		return i32(cfg.async_attn_max_splits)
	}
	if cfg.async_attn_enabled {
		return i32(32)
	}
	return i32(0)
}

pub fn (mut s ConfigStore) set_knob(key string, val string) !u64 {
	return s.update_knobs({
		key: val
	})
}

pub fn (mut s ConfigStore) set_vram_reserve_gib(gib f64) !RuntimeConfig {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	mut next := s.cfg
	next.graph_buckets = s.cfg.graph_buckets.clone()
	next.vram_reserve_gib = gib
	validate_config(next)!
	next.epoch = s.cfg.epoch + 1
	s.cfg = next
	return next
}

pub fn (mut s ConfigStore) restore_snapshot(prev RuntimeConfig) {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	mut restored := prev
	restored.graph_buckets = prev.graph_buckets.clone()
	s.cfg = restored
}

pub fn (mut s ConfigStore) reallocate_capacity(max_batch_size int, max_seq_len int, total_kv_tokens i64) !RuntimeConfig {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	mut next := s.cfg
	next.graph_buckets = s.cfg.graph_buckets.clone()
	if max_batch_size > 0 {
		next.max_batch_size = max_batch_size
		next.contexts = max_batch_size
	}
	if max_seq_len > 0 {
		next.max_seq_len = max_seq_len
	}
	if total_kv_tokens >= 0 {
		next.total_kv_tokens = total_kv_tokens
	}
	validate_config(next)!
	next.epoch = s.cfg.epoch + 1
	s.cfg = next
	return next
}

// update_knobs validates and commits updates atomically; cidr_validator and apply_hook
// execute while s.mu is held (non-reentrant: callbacks must not call ConfigStore methods).
pub fn (mut s ConfigStore) update_knobs(updates map[string]string) !u64 {
	s.mu.@lock()
	defer {
		s.mu.unlock()
	}
	mut next := s.cfg
	next.graph_buckets = s.cfg.graph_buckets.clone()
	mut keys := updates.keys()
	keys.sort()
	for k in keys {
		apply_knob_locked(mut next, k, updates[k], s.cidr_validator, s.prefill_fp4_disabled)!
	}
	validate_config(next)!
	next.epoch = s.cfg.epoch + 1
	s.cfg = next
	if hook := s.apply_hook {
		hook(&next)
	}
	return s.cfg.epoch
}

fn apply_knob_locked(mut cfg RuntimeConfig, key string, val string, cidr_validator ?CidrValidatorFn, prefill_fp4_disabled bool) ! {
	match key {
		'served_name' {
			clean := val.trim_space()
			if clean.len == 0 {
				return error(tag_violation('served_name must not be empty', 'served_name', 'not_empty', '{"min_len":1}'))
			}
			cfg.served_name = clean
		}
		'api_key' {
			cfg.api_key = val
		}
		'chunk_size' {
			v := parse_int_range(val, int(knob_descriptors()['chunk_size']!.min_v), cfg.max_seq_len, key)!
			cfg.chunk_size = v
			if cfg.shared_chunk_size > v {
				cfg.shared_chunk_size = v
			}
		}
		'shared_chunk_size' {
			cfg.shared_chunk_size = parse_int_range(val, int(knob_descriptors()['shared_chunk_size']!.min_v), cfg.chunk_size, key)!
		}
		'draft_tokens', 'mtp_draft_tokens' {
			v := parse_desc_int(val, key)!
			cfg.draft_tokens = v
			cfg.mtp_draft_tokens = v
		}
		'hybrid_tokens' {
			cfg.hybrid_tokens = parse_desc_int(val, key)!
		}
		'gs_mmap_enabled' {
			cfg.gs_mmap_enabled = parse_bool(val, key)!
		}
		'gs_mtp_ride' {
			cfg.gs_mtp_ride = parse_bool(val, key)!
		}
		'gs_union' {
			cfg.gs_union = parse_bool(val, key)!
		}
		'min_gs_draft_len' {
			cfg.min_gs_draft_len = parse_desc_int(val, key)!
		}
		'replay_max_tokens' {
			cfg.replay_max_tokens = parse_desc_int(val, key)!
		}
		'replay_gate_rounds' {
			cfg.replay_gate_rounds = parse_desc_int(val, key)!
		}
		'replay_relax_veto' {
			cfg.replay_relax_veto = parse_bool(val, key)!
		}
		'replay_skip_mtp' {
			cfg.replay_skip_mtp = parse_bool(val, key)!
		}
		'replay_batch_cap' {
			cfg.replay_batch_cap = parse_bool(val, key)!
		}
		'replay_ramp_cap' {
			cfg.replay_ramp_cap = parse_bool(val, key)!
		}
		'replay_hyst' {
			cfg.replay_hyst = parse_bool(val, key)!
		}
		'replay_anchor_chunk' {
			cfg.replay_anchor_chunk = parse_bool(val, key)!
		}
		'sealkv_enabled' {
			cfg.sealkv_enabled = parse_bool(val, key)!
		}
		'sealkv_tail_pages' {
			cfg.sealkv_tail_pages = parse_desc_int(val, key)!
		}
		'xpool_reclaim' {
			cfg.xpool_reclaim = parse_bool(val, key)!
		}
		'cow_snapshots' {
			cfg.cow_snapshots = parse_bool(val, key)!
		}
		'gdn_staged' {
			cfg.gdn_staged = parse_bool(val, key)!
		}
		'gdn_deltalog_window' {
			v := parse_desc_int(val, key)!
			if v !in [0, 8, 16] {
				return error(tag_violation('gdn_deltalog_window must be 0, 8, or 16: ${v}',
					'gdn_deltalog_window', 'enum_values', '{"enum_values":["0","8","16"]}'))
			}
			cfg.gdn_deltalog_window = v
		}
		'hc_int8' {
			cfg.hc_int8 = parse_bool(val, key)!
		}
		'hc_int4' {
			cfg.hc_int4 = parse_bool(val, key)!
		}
		'gr_coop_enabled' {
			cfg.gr_coop_enabled = parse_bool(val, key)!
		}
		'pdl_enabled' {
			cfg.pdl_enabled = parse_bool(val, key)!
		}
		'mtp_shortlist_blocks' {
			cfg.mtp_shortlist_blocks = parse_desc_int(val, key)!
		}
		'prefill_nvfp4_enabled' {
			cfg.prefill_nvfp4_enabled = parse_bool(val, key)!
		}
		'moe_spec_budget' {
			cfg.moe_spec_budget = parse_desc_int(val, key)!
		}
		'spec_tree_enabled' {
			cfg.spec_tree_enabled = parse_bool(val, key)!
		}
		'triangle_mix_start_qsa' {
			cfg.triangle_mix_start_qsa = parse_desc_int(val, key)!
		}
		'uniprefill_keep_ratio' {
			f := parse_desc_float(val, key)!
			cfg.uniprefill_keep_ratio = f32(f)
		}
		'qsa_sparse_enabled' {
			cfg.qsa_sparse_enabled = parse_bool(val, key)!
		}
		'lm_head_screen_enabled' {
			cfg.lm_head_screen_enabled = parse_bool(val, key)!
		}
		'draft_lm_32k_enabled' {
			cfg.draft_lm_32k_enabled = parse_bool(val, key)!
		}
		'batch_spec_enabled' {
			cfg.batch_spec_enabled = parse_bool(val, key)!
		}
		'spec_leviathan_enabled' {
			cfg.spec_leviathan_enabled = parse_bool(val, key)!
		}
		'batch_mr_splitkv_enabled' {
			cfg.batch_mr_splitkv_enabled = parse_bool(val, key)!
		}
		'batch_homogeneous_sampler_enabled' {
			cfg.batch_homogeneous_sampler_enabled = parse_bool(val, key)!
		}
		'dflash_block2_enabled' {
			cfg.dflash_block2_enabled = parse_bool(val, key)!
		}
		'dflash_block2_thresh' {
			f := parse_desc_float(val, key)!
			cfg.dflash_block2_thresh = f32(f)
		}
		'dflash_confidence_thresh' {
			f := parse_desc_float(val, key)!
			cfg.dflash_confidence_thresh = f32(f)
		}
		'dflash_tree_row_cost' {
			f := parse_desc_float(val, key)!
			cfg.dflash_tree_row_cost = f32(f)
		}
		'dflash_target_layer_offset' {
			cfg.dflash_target_layer_offset = parse_desc_int(val, key)!
		}
		'time_share_short_prompt_threshold' {
			cfg.time_share_short_prompt_threshold = parse_desc_int(val, key)!
		}
		'time_share_window_cap' {
			cfg.time_share_window_cap = parse_desc_int(val, key)!
		}
		'time_share_decode_share' {
			f := parse_desc_float(val, key)!
			cfg.time_share_decode_share = f32(f)
		}
		'dflash_pres_penalty_enabled' {
			cfg.dflash_pres_penalty_enabled = parse_bool(val, key)!
		}
		'dflash_mlp_fp8' {
			cfg.dflash_mlp_fp8 = parse_bool(val, key)!
		}
		'dflash_banded_lm_enabled' {
			cfg.dflash_banded_lm_enabled = parse_bool(val, key)!
		}
		'gdn_state_int8' {
			cfg.gdn_state_int8 = parse_bool(val, key)!
		}
		'moe_ballot_verify_enabled' {
			cfg.moe_ballot_verify_enabled = parse_bool(val, key)!
		}
		'spec_adapt_k' {
			cfg.spec_adapt_k = parse_bool(val, key)!
		}
		'aux_stream_overlap' {
			cfg.aux_stream_overlap = parse_bool(val, key)!
		}
		'async_attn_enabled' {
			cfg.async_attn_enabled = parse_bool(val, key)!
		}
		'async_attn_max_splits' {
			cfg.async_attn_max_splits = parse_desc_int(val, key)!
		}
		'nvfp4_4over6_enabled' {
			cfg.nvfp4_4over6_enabled = parse_bool(val, key)!
		}
		'moe_lda_enabled' {
			cfg.moe_lda_enabled = parse_bool(val, key)!
		}
		'gdn_state_ef_enabled' {
			cfg.gdn_state_ef_enabled = parse_bool(val, key)!
		}
		'hydragen_prefix_enabled' {
			cfg.hydragen_prefix_enabled = parse_bool(val, key)!
		}
		'suffix_replay_enabled' {
			cfg.suffix_replay_enabled = parse_bool(val, key)!
		}
		'xgrammar_cache_enabled' {
			cfg.xgrammar_cache_enabled = parse_bool(val, key)!
		}
		'sparse_spec_enabled' {
			cfg.sparse_spec_enabled = parse_bool(val, key)!
		}
		'dual_stream_dma' {
			cfg.dual_stream_dma = parse_bool(val, key)!
		}
		'moe_conf_topk' {
			cfg.moe_conf_topk = parse_bool(val, key)!
		}
		'moe_conf_thresh' {
			f := parse_desc_float(val, key)!
			cfg.moe_conf_thresh = f32(f)
		}
		'loop_passes' {
			cfg.loop_passes = parse_desc_int(val, key)!
		}
		'graph_buckets' {
			cfg.graph_buckets = parse_buckets(val)!
		}
		'ev_draft_enabled' {
			cfg.ev_draft_enabled = parse_bool(val, key)!
		}
		'photon_enabled' {
			cfg.photon_enabled = parse_bool(val, key)!
		}
		'profile_stages' {
			cfg.profile_stages = parse_bool(val, key)!
		}
		'sloweave_target_itl_ms' {
			cfg.sloweave_target_itl_ms = parse_desc_int(val, key)!
		}
		'recurrent_checkpoint_interval_pp' {
			cfg.recurrent_checkpoint_interval_pp = parse_desc_int(val, key)!
		}
		'default_enable_thinking' {
			v := val.trim_space().to_lower()
			if v !in ['auto', 'true', 'false'] {
				return error(tag_violation('default_enable_thinking must be auto, true, or false: ${val}',
					'default_enable_thinking', 'enum_values', '{"enum_values":["auto","true","false"]}'))
			}
			cfg.default_enable_thinking = v
		}
		'log_prompt' {
			cfg.log_prompt = parse_bool(val, key)!
		}
		'log_chat_requests' {
			cfg.log_chat_requests = parse_bool(val, key)!
		}
		'draft_mode' {
			v := val.trim_space().to_lower()
			if v !in ['mtp', 'hybrid', 'dflash', 'ngram', 'off'] {
				return error(tag_violation('draft_mode must be mtp, hybrid, dflash, ngram, or off: ${val}',
					'draft_mode', 'enum_values', '{"enum_values":["mtp","hybrid","dflash","ngram","off"]}'))
			}
			cfg.draft_mode = v
		}
		'loopcd_omega' {
			f := parse_desc_float(val, key)!
			cfg.loopcd_omega = f32(f)
		}
		'loopcd_ref' {
			cfg.loopcd_ref = parse_desc_int(val, key)!
		}
		'loop_cd_enabled' {
			cfg.loop_cd_enabled = parse_bool(val, key)!
		}
		'loop_cd_delta_thresh' {
			f := parse_desc_float(val, key)!
			cfg.loop_cd_delta_thresh = f32(f)
		}
		'loop_cd_conf_thresh' {
			f := parse_desc_float(val, key)!
			cfg.loop_cd_conf_thresh = f32(f)
		}
		'loop_recur_gate' {
			f := parse_desc_float(val, key)!
			cfg.loop_recur_gate = f32(f)
		}
		'answer_temp' {
			f := parse_desc_float(val, key)!
			cfg.answer_temp = f32(f)
		}
		'power_mode' {
			v := val.trim_space().to_lower()
			if v !in ['full', 'auto', 'eco'] {
				return error(tag_violation('power_mode must be full, auto, or eco: ${val}',
					'power_mode', 'enum_values', '{"enum_values":["full","auto","eco"]}'))
			}
			cfg.power_mode = v
		}
		'deterministic' {
			cfg.deterministic = parse_bool(val, key)!
		}
		'prefill_yield_chunks' {
			cfg.prefill_yield_chunks = parse_desc_int(val, key)!
		}
		'gpu_health_interval_s' {
			cfg.gpu_health_interval_s = parse_desc_int(val, key)!
		}
		'stall_sentinel_s' {
			cfg.stall_sentinel_s = parse_desc_int(val, key)!
		}
		'exit_if_gpu_dead' {
			cfg.exit_if_gpu_dead = parse_bool(val, key)!
		}
		'drop_cache_on_exit' {
			cfg.drop_cache_on_exit = parse_bool(val, key)!
		}
		'prefill_profile' {
			apply_prefill_profile_fp4(mut cfg, val, !prefill_fp4_disabled)!
		}
		'cluster_hosts' {
			cfg.cluster_hosts = val.trim_space()
		}
		'metrics_token' {
			cfg.metrics_token = val.trim_space()
		}
		'allowed_cidrs' {
			trimmed := val.trim_space()
			if vfn := cidr_validator {
				vfn(trimmed) or {
					return error(tag_violation('invalid allowed_cidrs: ${err}', 'allowed_cidrs',
						'parse', '{"type":"string"}'))
				}
			} else {
				contracts.validate_cidr_list_csv(trimmed) or {
					return error(tag_violation('invalid allowed_cidrs: ${err}', 'allowed_cidrs',
						'parse', '{"type":"string"}'))
				}
			}
			cfg.allowed_cidrs = trimmed
		}
		'otlp_endpoint' {
			cfg.otlp_endpoint = val.trim_space()
		}
		'gdn_state_fp32_mask' {
			s := val.trim_space()
			parsed := if s.starts_with('0x') || s.starts_with('0X') {
				strconv.parse_uint(s[2..], 16, 64) or {
					return error(tag_violation('invalid uint64 for gdn_state_fp32_mask: ${val}',
						key, 'parse', '{"type":"int"}'))
				}
			} else {
				strconv.parse_uint(s, 10, 64) or {
					return error(tag_violation('invalid uint64 for gdn_state_fp32_mask: ${val}',
						key, 'parse', '{"type":"int"}'))
				}
			}
			cfg.gdn_state_fp32_mask = parsed
		}
		'gdn_state_fp8s_mode' {
			cfg.gdn_state_fp8s_mode = parse_desc_int(val, key)!
		}
		'radix_tomography_refresh_interval' {
			cfg.radix_tomography_refresh_interval = parse_desc_int(val, key)!
		}
		'kv_wavefront_budget_enabled' {
			cfg.kv_wavefront_budget_enabled = parse_bool(val, key)!
		}
		'think_tombstone_rope_enabled' {
			cfg.think_tombstone_rope_enabled = parse_bool(val, key)!
		}
		'prefix_wait_ms' {
			cfg.prefix_wait_ms = parse_desc_int(val, key)!
		}
		'cjk_head_block' {
			cfg.cjk_head_block = parse_bool(val, key)!
		}
		'server_tools_enabled' {
			cfg.server_tools_enabled = parse_bool(val, key)!
		}
		'searxng_url' {
			cfg.searxng_url = val.trim_space()
		}
		'guard_score_mode' {
			v := val.trim_space().to_lower()
			if v !in ['off', 'receipt', 'enforce'] {
				return error(tag_violation('guard_score_mode must be off, receipt, or enforce: ${val}',
					'guard_score_mode', 'enum_values', '{"enum_values":["off","receipt","enforce"]}'))
			}
			cfg.guard_score_mode = v
		}
		'image_guard_mode' {
			v := val.trim_space().to_lower()
			if v !in ['upscale', 'replace', 'reject'] {
				return error(tag_violation('image_guard_mode must be upscale, replace, or reject: ${val}',
					'image_guard_mode', 'enum_values', '{"enum_values":["upscale","replace","reject"]}'))
			}
			cfg.image_guard_mode = v
		}
		'duo_attn_enabled' {
			cfg.duo_attn_enabled = parse_bool(val, key)!
		}
		'duo_attn_retrieval_head_ratio' {
			cfg.duo_attn_retrieval_head_ratio = f32(parse_desc_float(val, key)!)
		}
		'duo_attn_sink_tokens' {
			cfg.duo_attn_sink_tokens = parse_desc_int(val, key)!
		}
		'duo_attn_window_tokens' {
			cfg.duo_attn_window_tokens = parse_desc_int(val, key)!
		}
		'snap_kv_enabled' {
			cfg.snap_kv_enabled = parse_bool(val, key)!
		}
		'snap_kv_obs_window' {
			cfg.snap_kv_obs_window = parse_desc_int(val, key)!
		}
		'snap_kv_keep_ratio' {
			cfg.snap_kv_keep_ratio = f32(parse_desc_float(val, key)!)
		}
		'pyramid_kv_enabled' {
			cfg.pyramid_kv_enabled = parse_bool(val, key)!
		}
		'pyramid_kv_num_layers' {
			cfg.pyramid_kv_num_layers = parse_desc_int(val, key)!
		}
		'pyramid_kv_base_budget' {
			cfg.pyramid_kv_base_budget = parse_desc_int(val, key)!
		}
		'pyramid_kv_top_ratio' {
			cfg.pyramid_kv_top_ratio = f32(parse_desc_float(val, key)!)
		}
		'asym_cache_enabled' {
			cfg.asym_cache_enabled = parse_bool(val, key)!
		}
		'asym_cache_tile_align_pages' {
			cfg.asym_cache_tile_align_pages = parse_desc_int(val, key)!
		}
		'braid_kv_enabled' {
			cfg.braid_kv_enabled = parse_bool(val, key)!
		}
		'sgf_orbital_enabled' {
			cfg.sgf_orbital_enabled = parse_bool(val, key)!
		}
		'relaxkv_rerope' {
			cfg.relaxkv_rerope = parse_bool(val, key)!
		}
		'factorspec_fast_forward' {
			cfg.factorspec_fast_forward = parse_bool(val, key)!
		}
		'selective_prefill_qkv_fp16' {
			cfg.selective_prefill_qkv_fp16 = parse_bool(val, key)!
		}
		'swarm_dynamic_batch_enabled' {
			cfg.swarm_dynamic_batch_enabled = parse_bool(val, key)!
		}
		'vram_reserve_gib' {
			return error(tag_violation('boot-hard knob requires restart or POST /admin/reallocate: vram_reserve_gib',
				key, 'boot_hard', '{}'))
		}
		'port', 'model_dir', 'max_batch_size', 'max_seq_len', 'total_kv_tokens', 'contexts',
		'page_size',
		'ple_hot_rows', 'ple_markov_pref', 'ple_gpu_resident', 'disk_tier_limit_gb',
		'disk_cache_mb', 'sysmem_kv_mb', 'gs_mmap_path', 'disk_tier_path', 'weight_keeper_sock',
		'gdn_state_f16',
		'sysmem_recurrent_mb', 'sysmem_multimodal_mb', 'host_ram_reserve_mb', 'host_ram_limit_mb',
		'vision_enabled', 'ngram_ram', 'warmup',
		'loop_overlay_path', 'kva_split_layer', 'lora_spec', 'abl_proj_path', 'draft_model_dir',
		'dflash_model_dir', 'kv_resident_tokens', 'embed_host', 'prefill_head_alias', 'kv_codec',
		'pooling_mode', 'fault_log_path', 'request_log_path', 'request_log_max_mb', 'demo_tiny',
		'tls_cert_path', 'tls_key_path', 'usage_json_path', 'tui_sixel', 'ui_locale',
		'lifeline_ppid', 'ledger_path', 'obscura_bin', 'memory_data_dir',
		'image_agent_blob_offload_dir',
		'web_fetch_allowed_nets' {
			return error(tag_violation('boot-hard knob requires restart: ${key}', key,
				'boot_hard', '{}'))
		}
		else {
			// Descriptor table is the single source for the valid-name list
			// (unknown-knob 400 enumerates it — server-side counterpart of the
			// unknown-tool-pin precedent, thread:6afb3cd1 rubric).
			valid := str_arr_json(knob_names_sorted())
			return error(tag_violation('unknown knob: ${key} (valid knobs: ${knob_names_sorted().join(', ')})',
				key, 'unknown_knob', '{"valid_knobs":${valid}}'))
		}
	}
}
