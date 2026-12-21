// Scope: Server-level config validation, admin knob hot-apply, and snapshot propagation.
// Targets: ConfigStore, validate_config, launcher parity defaults, and GET/POST /admin/knobs contracts.
// Invariants: invalid page sizes rejected, write-only fields redacted, and hot changes propagate atomically.
module main

import cognition
import config
import kv
import net.http
import server

fn test_runtime_config_and_sampler_defaults() {
	cfg := config.RuntimeConfig{}
	assert cfg.chunk_size == 16384
	assert cfg.shared_chunk_size == 4096
	assert cfg.page_size == 256
	assert cfg.max_batch_size == 6
	assert cfg.max_seq_len == 393216
	assert cfg.ev_draft_enabled == true
	assert cfg.profile_stages == false
	assert cfg.mtp_draft_tokens == 3
	assert cfg.replay_max_tokens == 1023
	assert cfg.graph_buckets == [1, 2, 4, 6, 8, 16, 32, 48, 64, 128, 256]
	assert cfg.pooling_mode == 'mean'
	cfg_last := config.RuntimeConfig{
		pooling_mode: 'last'
	}
	assert cfg_last.pooling_mode == 'last'
	config.validate_config(cfg) or { assert false, 'default RuntimeConfig invalid: ${err}' }

	sp := cognition.SamplerParams{}
	assert sp.repetition_penalty == f32(1.0)
	norm := cognition.normalize_sampler_params(cognition.SamplerParams{
		repetition_penalty: 0.0
		max_tokens:         0
	})
	assert norm.repetition_penalty == f32(1.0)
	assert norm.max_tokens == 1
}

fn test_validate_config_rejects_invalid_page_size() {
	bad_sizes := [0, -16, 100, 128, 512, 1024]
	for ps in bad_sizes {
		cfg := config.RuntimeConfig{
			page_size: ps
		}
		mut rejected := false
		config.validate_config(cfg) or { rejected = true }
		assert rejected, 'page_size=${ps} should have been rejected'
	}

	// Non-positive port and shared_chunk_size > chunk_size must also fail.
	mut bad_port := false
	config.validate_config(config.RuntimeConfig{ port: 0 }) or { bad_port = true }
	assert bad_port

	mut bad_chunk := false
	config.validate_config(config.RuntimeConfig{
		chunk_size:        1024
		shared_chunk_size: 2048
	}) or { bad_chunk = true }
	assert bad_chunk
}

fn test_admin_knobs_hot_apply_and_snapshot_propagation() {
	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{
		api_key: 'knobs-secret'
	})
	auth := http.new_header(key: .authorization, value: 'Bearer knobs-secret')

	// Hot-apply ev_draft_enabled, mtp_draft_tokens, and profile_stages.
	r_post := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"ev_draft_enabled":false,"mtp_draft_tokens":4,"profile_stages":true}'
	})
	assert r_post.status_code == 200
	assert r_post.body.contains('"ok":true')

	// Verify snapshot propagation inside ConfigStore.
	snap := cs.snapshot()
	assert snap.ev_draft_enabled == false
	assert snap.mtp_draft_tokens == 4
	assert snap.draft_tokens == 4
	assert snap.profile_stages == true
	assert snap.epoch == 1

	// Verify GET /admin/knobs reflects all three hot-applied values.
	r_get := h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: auth
	})
	assert r_get.status_code == 200
	assert r_get.body.contains('"ev_draft_enabled":false')
	assert r_get.body.contains('"mtp_draft_tokens":4')
	assert r_get.body.contains('"profile_stages":true')

	// Boot-hard knob (page_size) must be rejected with 400 + reason=boot_hard.
	r_hard := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"page_size":128}'
	})
	assert r_hard.status_code == 400
	assert r_hard.body.contains('"reason":"boot_hard"')

	// Transactional rollback: invalid batch leaves snapshot & epoch untouched.
	mut failed := false
	_ = cs.update_knobs({
		'ev_draft_enabled': 'true'
		'mtp_draft_tokens': '999'
	}) or {
		failed = true
		u64(0)
	}
	assert failed
	after := cs.snapshot()
	assert after.ev_draft_enabled == false
	assert after.mtp_draft_tokens == 4
	assert after.epoch == 1

	// Wave R-A knobs: defaults, hot-apply, GET reflection, and enum/range validation.
	assert after.gdn_deltalog_window == 16
	assert after.mtp_shortlist_blocks == 0
	assert after.gr_coop_enabled == true

	r_ra := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"gdn_deltalog_window":8,"mtp_shortlist_blocks":256,"gr_coop_enabled":false}'
	})
	assert r_ra.status_code == 200
	ra_snap := cs.snapshot()
	assert ra_snap.gdn_deltalog_window == 8
	assert ra_snap.mtp_shortlist_blocks == 256
	assert ra_snap.gr_coop_enabled == false

	r_ra_get := h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: auth
	})
	assert r_ra_get.status_code == 200
	assert r_ra_get.body.contains('"gdn_deltalog_window":8')
	assert r_ra_get.body.contains('"mtp_shortlist_blocks":256')
	assert r_ra_get.body.contains('"gr_coop_enabled":false')

	// Invalid gdn_deltalog_window (not 0/8/16) must be rejected with 400.
	r_bad_dl := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"gdn_deltalog_window":4}'
	})
	assert r_bad_dl.status_code == 400

	// Wave R-B knobs: defaults, hot-apply, GET reflection, and range validation.
	assert ra_snap.prefill_nvfp4_enabled == true
	assert ra_snap.moe_spec_budget == 0
	assert ra_snap.spec_tree_enabled == false
	assert ra_snap.triangle_mix_start_qsa == 0
	assert ra_snap.uniprefill_keep_ratio == f32(1.0)

	r_rb := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"prefill_nvfp4_enabled":true,"moe_spec_budget":48,"spec_tree_enabled":true,"triangle_mix_start_qsa":4,"uniprefill_keep_ratio":0.5}'
	})
	assert r_rb.status_code == 200
	rb_snap := cs.snapshot()
	assert rb_snap.prefill_nvfp4_enabled == true
	assert rb_snap.moe_spec_budget == 48
	assert rb_snap.spec_tree_enabled == true
	assert rb_snap.triangle_mix_start_qsa == 4
	assert rb_snap.uniprefill_keep_ratio > f32(0.49) && rb_snap.uniprefill_keep_ratio < f32(0.51)

	r_rb_get := h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: auth
	})
	assert r_rb_get.status_code == 200
	assert r_rb_get.body.contains('"prefill_nvfp4_enabled":true')
	assert r_rb_get.body.contains('"moe_spec_budget":48')
	assert r_rb_get.body.contains('"spec_tree_enabled":true')
	assert r_rb_get.body.contains('"triangle_mix_start_qsa":4')
	assert r_rb_get.body.contains('"uniprefill_keep_ratio":0.500')

	// Invalid Wave R-B ranges must be rejected with 400.
	r_bad_rb1 := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"moe_spec_budget":600}'
	})
	assert r_bad_rb1.status_code == 400
	r_bad_rb2 := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"uniprefill_keep_ratio":0.1}'
	})
	assert r_bad_rb2.status_code == 400
	r_bad_rb3 := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"triangle_mix_start_qsa":99}'
	})
	assert r_bad_rb3.status_code == 400

	// Wave R-C knobs: defaults, hot-apply, snapshot propagation, and GET reflection.
	assert rb_snap.lm_head_screen_enabled == true
	assert rb_snap.draft_lm_32k_enabled == true
	assert rb_snap.gdn_state_int8 == false
	assert rb_snap.moe_ballot_verify_enabled == false
	assert rb_snap.photon_enabled == false
	assert rb_snap.spec_adapt_k == true
	assert rb_snap.aux_stream_overlap == true

	r_rc := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"lm_head_screen_enabled":false,"draft_lm_32k_enabled":false,"gdn_state_int8":true,"moe_ballot_verify_enabled":true,"spec_adapt_k":false,"aux_stream_overlap":false}'
	})
	assert r_rc.status_code == 200
	rc_snap := cs.snapshot()
	assert rc_snap.lm_head_screen_enabled == false
	assert rc_snap.draft_lm_32k_enabled == false
	assert rc_snap.gdn_state_int8 == true
	assert rc_snap.moe_ballot_verify_enabled == true
	assert rc_snap.spec_adapt_k == false
	assert rc_snap.aux_stream_overlap == false

	r_rc_get := h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: auth
	})
	assert r_rc_get.status_code == 200
	assert r_rc_get.body.contains('"lm_head_screen_enabled":false')
	assert r_rc_get.body.contains('"draft_lm_32k_enabled":false')
	assert r_rc_get.body.contains('"gdn_state_int8":true')
	assert r_rc_get.body.contains('"moe_ballot_verify_enabled":true')
	assert r_rc_get.body.contains('"spec_adapt_k":false')
	assert r_rc_get.body.contains('"aux_stream_overlap":false')

	// Pass 42 live-configurable toggles (zero hardcoded switches): defaults, hot-apply, and GET reflection.
	assert rc_snap.batch_spec_enabled == false
	assert rc_snap.spec_leviathan_enabled == true
	assert rc_snap.batch_mr_splitkv_enabled == true
	assert rc_snap.batch_homogeneous_sampler_enabled == true
	assert rc_snap.dflash_block2_enabled == false
	assert rc_snap.dflash_block2_thresh > f32(0.74) && rc_snap.dflash_block2_thresh < f32(0.76)
	assert rc_snap.dflash_confidence_thresh > f32(0.04) && rc_snap.dflash_confidence_thresh < f32(0.06)
	assert rc_snap.dflash_tree_row_cost > f32(0.02) && rc_snap.dflash_tree_row_cost < f32(0.03)
	assert rc_snap.dflash_target_layer_offset == 0
	assert rc_snap.time_share_short_prompt_threshold == 256

	r_p42 := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"batch_spec_enabled":true,"spec_leviathan_enabled":false,"batch_mr_splitkv_enabled":false,"batch_homogeneous_sampler_enabled":false,"dflash_block2_enabled":true,"dflash_block2_thresh":0.60,"dflash_confidence_thresh":0.10,"dflash_tree_row_cost":0.05,"dflash_target_layer_offset":-1,"time_share_short_prompt_threshold":512}'
	})
	assert r_p42.status_code == 200
	p42_snap := cs.snapshot()
	assert p42_snap.batch_spec_enabled == true
	assert p42_snap.spec_leviathan_enabled == false
	assert p42_snap.batch_mr_splitkv_enabled == false
	assert p42_snap.batch_homogeneous_sampler_enabled == false
	assert p42_snap.dflash_block2_enabled == true
	assert p42_snap.dflash_block2_thresh > f32(0.59) && p42_snap.dflash_block2_thresh < f32(0.61)
	assert p42_snap.dflash_confidence_thresh > f32(0.09) && p42_snap.dflash_confidence_thresh < f32(0.11)
	assert p42_snap.dflash_tree_row_cost > f32(0.04) && p42_snap.dflash_tree_row_cost < f32(0.06)
	assert p42_snap.dflash_target_layer_offset == -1
	assert p42_snap.time_share_short_prompt_threshold == 512

	r_p42_get := h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: auth
	})
	assert r_p42_get.status_code == 200
	assert r_p42_get.body.contains('"batch_spec_enabled":true')
	assert r_p42_get.body.contains('"spec_leviathan_enabled":false')
	assert r_p42_get.body.contains('"batch_mr_splitkv_enabled":false')
	assert r_p42_get.body.contains('"batch_homogeneous_sampler_enabled":false')
	assert r_p42_get.body.contains('"dflash_block2_enabled":true')
	assert r_p42_get.body.contains('"dflash_target_layer_offset":-1')
	assert r_p42_get.body.contains('"time_share_short_prompt_threshold":512')

	// Pass 43 live knobs: dflash_pres_penalty_enabled, time_share_window_cap, time_share_decode_share.
	assert p42_snap.dflash_pres_penalty_enabled == true
	assert p42_snap.time_share_window_cap == 1024
	assert p42_snap.time_share_decode_share > f32(0.69) && p42_snap.time_share_decode_share < f32(0.71)
	r_p43 := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"dflash_pres_penalty_enabled":false,"time_share_window_cap":512,"time_share_decode_share":0.85}'
	})
	assert r_p43.status_code == 200
	p43_snap := cs.snapshot()
	assert p43_snap.dflash_pres_penalty_enabled == false
	assert p43_snap.time_share_window_cap == 512
	assert p43_snap.time_share_decode_share > f32(0.84) && p43_snap.time_share_decode_share < f32(0.86)
	r_p43_get := h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: auth
	})
	assert r_p43_get.status_code == 200
	assert r_p43_get.body.contains('"dflash_pres_penalty_enabled":false')
	assert r_p43_get.body.contains('"time_share_window_cap":512')

	// Wave R-D knobs: defaults (all true), hot-apply, snapshot propagation, and GET reflection.
	assert rc_snap.nvfp4_4over6_enabled == true
	assert rc_snap.moe_lda_enabled == true
	assert rc_snap.gdn_state_ef_enabled == true
	assert rc_snap.hydragen_prefix_enabled == true
	assert rc_snap.suffix_replay_enabled == true
	assert rc_snap.xgrammar_cache_enabled == true
	assert rc_snap.sparse_spec_enabled == false

	r_rd := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"nvfp4_4over6_enabled":false,"moe_lda_enabled":false,"gdn_state_ef_enabled":false,"hydragen_prefix_enabled":false,"suffix_replay_enabled":false,"xgrammar_cache_enabled":false,"sparse_spec_enabled":false}'
	})
	assert r_rd.status_code == 200
	rd_snap := cs.snapshot()
	assert rd_snap.nvfp4_4over6_enabled == false
	assert rd_snap.moe_lda_enabled == false
	assert rd_snap.gdn_state_ef_enabled == false
	assert rd_snap.hydragen_prefix_enabled == false
	assert rd_snap.suffix_replay_enabled == false
	assert rd_snap.xgrammar_cache_enabled == false
	assert rd_snap.sparse_spec_enabled == false

	r_rd_get := h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: auth
	})
	assert r_rd_get.status_code == 200
	assert r_rd_get.body.contains('"nvfp4_4over6_enabled":false')
	assert r_rd_get.body.contains('"moe_lda_enabled":false')
	assert r_rd_get.body.contains('"gdn_state_ef_enabled":false')
	assert r_rd_get.body.contains('"hydragen_prefix_enabled":false')
	assert r_rd_get.body.contains('"suffix_replay_enabled":false')
	assert r_rd_get.body.contains('"xgrammar_cache_enabled":false')
	assert r_rd_get.body.contains('"sparse_spec_enabled":false')

	r_rd_on := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"nvfp4_4over6_enabled":true,"moe_lda_enabled":true,"gdn_state_ef_enabled":true,"hydragen_prefix_enabled":true,"suffix_replay_enabled":true,"xgrammar_cache_enabled":true,"sparse_spec_enabled":true}'
	})
	assert r_rd_on.status_code == 200
	rd_on_snap := cs.snapshot()
	assert rd_on_snap.nvfp4_4over6_enabled == true
	assert rd_on_snap.moe_lda_enabled == true
	assert rd_on_snap.gdn_state_ef_enabled == true
	assert rd_on_snap.hydragen_prefix_enabled == true
	assert rd_on_snap.suffix_replay_enabled == true
	assert rd_on_snap.xgrammar_cache_enabled == true
	assert rd_on_snap.sparse_spec_enabled == true

	r_vr := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"vram_reserve_gib":10.5}'
	})
	assert r_vr.status_code == 200
	assert cs.snapshot().vram_reserve_gib == 10.5
}

fn test_prod_launcher_parity_knobs() {
	cfg := config.RuntimeConfig{}
	assert cfg.sysmem_recurrent_mb == 4096
	assert cfg.recurrent_checkpoint_interval_pp == 32768
	assert cfg.sysmem_multimodal_mb == 2048
	assert cfg.vision_enabled == true
	assert cfg.ngram_ram == false
	assert cfg.warmup == true
	assert cfg.default_enable_thinking == 'auto'
	assert cfg.log_prompt == false
	assert cfg.log_chat_requests == false
	assert cfg.loop_overlay_path == ''
	assert cfg.draft_mode == 'hybrid'
	config.validate_config(cfg) or { assert false, 'default RuntimeConfig invalid: ${err}' }

	descs := config.knob_descriptors()
	hot_knobs := ['recurrent_checkpoint_interval_pp', 'default_enable_thinking', 'log_prompt',
		'log_chat_requests', 'draft_mode']
	for k in hot_knobs {
		d := descs[k] or {
			assert false, 'missing descriptor for hot knob ${k}'
			config.KnobDescriptor{}
		}
		assert d.hot == true, 'expected ${k} to be hot'
	}
	hard_knobs := ['sysmem_recurrent_mb', 'sysmem_multimodal_mb', 'vision_enabled', 'ngram_ram',
		'warmup', 'loop_overlay_path']
	for k in hard_knobs {
		d := descs[k] or {
			assert false, 'missing descriptor for boot-hard knob ${k}'
			config.KnobDescriptor{}
		}
		assert d.hot == false, 'expected ${k} to be boot-hard'
	}

	mut cs := config.new_config_store(config.RuntimeConfig{})
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{
		api_key: 'parity-secret'
	})
	auth := http.new_header(key: .authorization, value: 'Bearer parity-secret')

	// Hot-apply all 5 hot parity knobs and verify snapshot + GET reflection.
	r_hot := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"recurrent_checkpoint_interval_pp":0,"default_enable_thinking":"false","log_prompt":true,"log_chat_requests":true,"draft_mode":"ngram"}'
	})
	assert r_hot.status_code == 200
	snap := cs.snapshot()
	assert snap.recurrent_checkpoint_interval_pp == 0
	assert snap.default_enable_thinking == 'false'
	assert snap.log_prompt == true
	assert snap.log_chat_requests == true
	assert snap.draft_mode == 'ngram'

	r_get := h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: auth
	})
	assert r_get.status_code == 200
	assert r_get.body.contains('"sysmem_recurrent_mb":4096')
	assert r_get.body.contains('"recurrent_checkpoint_interval_pp":0')
	assert r_get.body.contains('"sysmem_multimodal_mb":2048')
	assert r_get.body.contains('"vision_enabled":true')
	assert r_get.body.contains('"ngram_ram":false')
	assert r_get.body.contains('"warmup":true')
	assert r_get.body.contains('"default_enable_thinking":"false"')
	assert r_get.body.contains('"log_prompt":true')
	assert r_get.body.contains('"log_chat_requests":true')
	assert r_get.body.contains('"loop_overlay_path":""')
	assert r_get.body.contains('"draft_mode":"ngram"')

	// Boot-hard parity knobs must be rejected via POST with 400 + boot_hard.
	hard_payloads := [
		'{"sysmem_recurrent_mb":8192}',
		'{"sysmem_multimodal_mb":4096}',
		'{"vision_enabled":false}',
		'{"ngram_ram":true}',
		'{"warmup":false}',
		'{"loop_overlay_path":"/tmp/overlay.safetensors"}',
	]
	for body in hard_payloads {
		r_hard := h.handle(http.Request{
			method: .post
			url:    '/admin/knobs'
			header: auth
			data:   body
		})
		assert r_hard.status_code == 400, 'expected 400 for boot-hard payload ${body}'
		assert r_hard.body.contains('"reason":"boot_hard"'), 'expected boot_hard for ${body}'
	}

	// Enum validation for draft_mode and default_enable_thinking.
	r_bad_dm := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"draft_mode":"invalid"}'
	})
	assert r_bad_dm.status_code == 400
	r_bad_et := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"default_enable_thinking":"maybe"}'
	})
	assert r_bad_et.status_code == 400

	// Range checks via POST and validate_config.
	r_bad_pp := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"recurrent_checkpoint_interval_pp":300000}'
	})
	assert r_bad_pp.status_code == 400

	mut bad_rec := false
	config.validate_config(config.RuntimeConfig{ sysmem_recurrent_mb: 600000 }) or { bad_rec = true }
	assert bad_rec
	mut bad_rec_neg := false
	config.validate_config(config.RuntimeConfig{ sysmem_recurrent_mb: -1 }) or { bad_rec_neg = true }
	assert bad_rec_neg

	mut bad_pp := false
	config.validate_config(config.RuntimeConfig{ recurrent_checkpoint_interval_pp: 262145 }) or { bad_pp = true }
	assert bad_pp
	mut bad_pp_neg := false
	config.validate_config(config.RuntimeConfig{ recurrent_checkpoint_interval_pp: -1 }) or { bad_pp_neg = true }
	assert bad_pp_neg

	mut bad_mm := false
	config.validate_config(config.RuntimeConfig{ sysmem_multimodal_mb: 70000 }) or { bad_mm = true }
	assert bad_mm
	mut bad_mm_neg := false
	config.validate_config(config.RuntimeConfig{ sysmem_multimodal_mb: -1 }) or { bad_mm_neg = true }
	assert bad_mm_neg

	mut bad_dm_cfg := false
	config.validate_config(config.RuntimeConfig{ draft_mode: 'bogus' }) or { bad_dm_cfg = true }
	assert bad_dm_cfg
	mut bad_et_cfg := false
	config.validate_config(config.RuntimeConfig{ default_enable_thinking: 'yes' }) or { bad_et_cfg = true }
	assert bad_et_cfg
}

fn test_knobs_descriptors_and_hot_apply() {
	cfg := config.RuntimeConfig{}
	assert cfg.loopcd_omega == f32(0.0)
	assert cfg.loopcd_ref == 0
	assert cfg.answer_temp == f32(-1.0)
	assert cfg.kva_split_layer == -1
	assert cfg.kv_codec == 'nvfp4'
	assert cfg.power_mode == 'auto'
	assert cfg.deterministic == false
	assert cfg.prefill_yield_chunks == 0
	assert cfg.warmup == true

	mut cs := config.new_config_store(cfg)
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{
		api_key: 'w2c-secret'
	})
	auth := http.new_header(key: .authorization, value: 'Bearer w2c-secret')

	// Hot-apply extended runtime knobs.
	r_post := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"loopcd_omega":0.35,"loopcd_ref":1,"answer_temp":0.25,"power_mode":"eco","deterministic":true,"prefill_yield_chunks":4}'
	})
	assert r_post.status_code == 200
	snap := cs.snapshot()
	assert snap.loopcd_omega > f32(0.34) && snap.loopcd_omega < f32(0.36)
	assert snap.loopcd_ref == 1
	assert snap.answer_temp > f32(0.24) && snap.answer_temp < f32(0.26)
	assert snap.power_mode == 'eco'
	assert snap.deterministic == true
	assert snap.prefill_yield_chunks == 4

	// Boot-hard runtime knobs must reject with 400 boot_hard.
	for hard_body in ['{"kva_split_layer":8}', '{"lora_spec":"a.safetensors"}', '{"kv_codec":"fp8"}', '{"embed_host":true}'] {
		rh := h.handle(http.Request{
			method: .post
			url:    '/admin/knobs'
			header: auth
			data:   hard_body
		})
		assert rh.status_code == 400
		assert rh.body.contains('"reason":"boot_hard"')
	}

	// Range / enum validation failures.
	mut bad_pm := false
	config.validate_config(config.RuntimeConfig{ power_mode: 'turbo' }) or { bad_pm = true }
	assert bad_pm
	mut bad_codec := false
	config.validate_config(config.RuntimeConfig{ kv_codec: 'invalid' }) or { bad_codec = true }
	assert bad_codec
	mut bad_omega := false
	config.validate_config(config.RuntimeConfig{ loopcd_omega: 5.0 }) or { bad_omega = true }
	assert bad_omega
}

fn test_infra_knobs_descriptors_and_profiles() {
	cfg := config.RuntimeConfig{}
	assert cfg.gpu_health_interval_s == 5
	assert cfg.stall_sentinel_s == 120
	assert cfg.exit_if_gpu_dead == true
	assert cfg.fault_log_path == ''
	assert cfg.request_log_path == ''
	assert cfg.request_log_max_mb == 64
	assert cfg.drop_cache_on_exit == false
	assert cfg.prefill_profile == 'balanced'
	assert cfg.demo_tiny == false
	config.validate_config(cfg) or { assert false, 'default RuntimeConfig invalid: ${err}' }

	descs := config.knob_descriptors()
	for k in ['gpu_health_interval_s', 'stall_sentinel_s', 'exit_if_gpu_dead', 'drop_cache_on_exit',
		'prefill_profile'] {
		d := descs[k] or {
			assert false, 'missing descriptor for hot knob ${k}'
			config.KnobDescriptor{}
		}
		assert d.hot == true, 'expected ${k} to be hot'
	}
	for k in ['fault_log_path', 'request_log_path', 'request_log_max_mb', 'demo_tiny'] {
		d := descs[k] or {
			assert false, 'missing descriptor for boot-hard knob ${k}'
			config.KnobDescriptor{}
		}
		assert d.hot == false, 'expected ${k} to be boot-hard'
	}

	mut cs := config.new_config_store(cfg)
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{
		api_key: 'w2e-secret'
	})
	auth := http.new_header(key: .authorization, value: 'Bearer w2e-secret')

	// Hot-apply prefill_profile preset expansion knobs.
	r_post := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"gpu_health_interval_s":10,"stall_sentinel_s":60,"exit_if_gpu_dead":false,"drop_cache_on_exit":true,"prefill_profile":"low_latency"}'
	})
	assert r_post.status_code == 200
	snap := cs.snapshot()
	assert snap.gpu_health_interval_s == 10
	assert snap.stall_sentinel_s == 60
	assert snap.exit_if_gpu_dead == false
	assert snap.drop_cache_on_exit == true
	assert snap.prefill_profile == 'low_latency'
	assert snap.chunk_size == 4096
	assert snap.prefill_yield_chunks == 2

	r_get := h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: auth
	})
	assert r_get.status_code == 200
	assert r_get.body.contains('"gpu_health_interval_s":10')
	assert r_get.body.contains('"stall_sentinel_s":60')
	assert r_get.body.contains('"exit_if_gpu_dead":false')
	assert r_get.body.contains('"drop_cache_on_exit":true')
	assert r_get.body.contains('"prefill_profile":"low_latency"')

	// Boot-hard prefill/runtime knobs must reject with 400 boot_hard.
	for hard_body in ['{"fault_log_path":"/tmp/f.jsonl"}', '{"request_log_path":"/tmp/r.jsonl"}',
		'{"request_log_max_mb":128}', '{"demo_tiny":true}'] {
		rh := h.handle(http.Request{
			method: .post
			url:    '/admin/knobs'
			header: auth
			data:   hard_body
		})
		assert rh.status_code == 400
		assert rh.body.contains('"reason":"boot_hard"')
	}

	// Range / enum validation failures.
	mut bad_int := false
	config.validate_config(config.RuntimeConfig{ gpu_health_interval_s: 0 }) or { bad_int = true }
	assert bad_int
	mut bad_max_mb := false
	config.validate_config(config.RuntimeConfig{ request_log_max_mb: 0 }) or { bad_max_mb = true }
	assert bad_max_mb
	mut bad_prof := false
	config.validate_config(config.RuntimeConfig{ prefill_profile: 'invalid' }) or { bad_prof = true }
	assert bad_prof
}

fn test_w4d_p3_config_knobs_roundtrip_write_only_and_boot_hard() {
	mut cs := config.new_config_store(config.RuntimeConfig{
		api_key: 'admin-key'
	})
	mut pt := kv.new_page_table(16, 256, true, true)
	mut h := server.new_handler(mut cs, mut pt, server.ServerOptions{
		dry_run: true
		api_key: 'admin-key'
	})
	mut auth := http.new_header()
	auth.add(.authorization, 'Bearer admin-key')

	// Hot-apply write_only metrics_token and ui_locale enum knobs.
	r_post := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"metrics_token":"m-secret-99","allowed_cidrs":"10.0.0.0/8","otlp_endpoint":"http://127.0.0.1:4318","tui_sixel":true,"ui_locale":"fr"}'
	})
	assert r_post.status_code == 200
	snap := cs.snapshot()
	assert snap.metrics_token == 'm-secret-99'
	assert snap.allowed_cidrs == '10.0.0.0/8'
	assert snap.otlp_endpoint == 'http://127.0.0.1:4318'
	assert snap.tui_sixel == true
	assert snap.ui_locale == 'fr'

	// write_only secret redaction proof: GET /admin/knobs must NEVER leak metrics_token.
	r_get := h.handle(http.Request{
		method: .get
		url:    '/admin/knobs'
		header: auth
	})
	assert r_get.status_code == 200
	assert !r_get.body.contains('m-secret-99')
	assert r_get.body.contains('"allowed_cidrs":"10.0.0.0/8"')
	assert r_get.body.contains('"ui_locale":"fr"')
	assert r_get.body.contains('"tui_sixel":true')

	// Adversarial invalid ui_locale enum must reject with 400 enum_values.
	r_bad_loc := h.handle(http.Request{
		method: .post
		url:    '/admin/knobs'
		header: auth
		data:   '{"ui_locale":"klingon"}'
	})
	assert r_bad_loc.status_code == 400
	assert r_bad_loc.body.contains('"reason":"enum_values"')

	// Boot-hard substrate knobs must reject with 400 boot_hard.
	for hard_body in ['{"tls_cert_path":"/etc/esv/c.pem"}', '{"tls_key_path":"/etc/esv/k.pem"}',
		'{"usage_json_path":"/tmp/u.json"}', '{"lifeline_ppid":1234}', '{"ledger_path":"/tmp/l.jsonl"}'] {
		rh := h.handle(http.Request{
			method: .post
			url:    '/admin/knobs'
			header: auth
			data:   hard_body
		})
		assert rh.status_code == 400
		assert rh.body.contains('"reason":"boot_hard"')
	}
}
